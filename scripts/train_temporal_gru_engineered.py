"""Train a bidirectional GRU on the same stands and inputs as the CNN/Transformer.

The saved CNN preprocessing is reused. Training uses only the shared train
split; the best checkpoint is selected by validation macro F1. Frozen CNN and
Transformer validation scores are shown for comparison. No test stands are
scored in this script.

From the repository root:
    python -u scripts/train_temporal_gru_engineered.py \
        --output-dir outputs/temporal_gru_seed42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from compare_temporal_cnn_engineered import (
    DEFAULT_DATA,
    DEFAULT_HEIGHT,
    DEFAULT_SOIL,
    ROOT,
    build_engineered_features,
    transform_engineered,
    transform_temporal,
)
from predict_temporal_cnn_engineered import load_bundle
from prepare_metsaregister_2022_features import read_aux_table
from train_temporal_attention_engineered import group_accuracy, predict


class TemporalGRUFusion(nn.Module):
    """Use observed windows in date order and fuse their output with stand data."""

    def __init__(self, feature_count: int, auxiliary_count: int,
                 class_count: int, window_count: int, hidden: int = 32) -> None:
        super().__init__()
        self.feature_count = feature_count
        self.window_count = window_count
        # The final temporal channel is calendar position; the other extra
        # channel is the observation mask, used to remove missing windows.
        self.gru = nn.GRU(input_size=feature_count + 1, hidden_size=hidden,
                          num_layers=1, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 4 + auxiliary_count, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, class_count),
        )

    def forward(self, sequence: torch.Tensor, auxiliary: torch.Tensor) -> torch.Tensor:
        if sequence.shape[1] != self.feature_count + 2 or sequence.shape[2] != self.window_count:
            raise ValueError("Temporal input differs from the training schema")
        observed = sequence[:, -2, :] > 0.5
        lengths = observed.sum(dim=1)
        if not (lengths > 0).all():
            raise ValueError("A stand has no observed windows")
        # Keep calendar position with each observed measurement so gaps retain
        # their timing after missing windows are removed from the GRU input.
        values = torch.cat((sequence[:, :self.feature_count, :],
                            sequence[:, -1:, :]), dim=1).transpose(1, 2)
        batch, windows, channels = values.shape
        positions = torch.arange(windows, device=values.device).expand(batch, windows)
        sort_key = torch.where(observed, positions, windows + positions)
        order = sort_key.argsort(dim=1)
        compact = values.gather(1, order.unsqueeze(-1).expand(-1, -1, channels))
        packed = pack_padded_sequence(compact, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        encoded, _ = self.gru(packed)
        padded, _ = pad_packed_sequence(encoded, batch_first=True,
                                        total_length=windows)
        valid = positions < lengths.unsqueeze(1)
        mean = (padded * valid.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(1)
        maximum = padded.masked_fill(~valid.unsqueeze(-1), -1e4).amax(dim=1)
        return self.classifier(torch.cat((mean, maximum, auxiliary), dim=1))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cnn-model-dir", type=Path,
                        default=ROOT / "outputs/combined_cnn_seed42")
    parser.add_argument("--attention-model-dir", type=Path,
                        default=ROOT / "outputs/temporal_attention_seed42")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--height", type=Path, default=DEFAULT_HEIGHT)
    parser.add_argument("--soil", type=Path, default=DEFAULT_SOIL)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    for name in ("epochs", "patience", "batch_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    for path in (args.data, args.height, args.soil):
        if not path.is_file():
            parser.error(f"Input file not found: {path}")

    cnn, temporal_state, engineered_state = load_bundle(args.cnn_model_dir)
    attention_manifest_path = args.attention_model_dir / "manifest.json"
    attention_scaling_path = args.attention_model_dir / "preprocessing.npz"
    for path in (attention_manifest_path, attention_scaling_path):
        if not path.is_file():
            parser.error(f"Attention reference artifact not found: {path}")
    attention = json.loads(attention_manifest_path.read_text(encoding="utf-8"))
    if attention.get("format_version") != 1 or attention.get("model") != "TemporalAttentionFusion":
        raise ValueError("Unsupported attention reference bundle")
    if attention.get("source_sha256") != cnn["source_sha256"]:
        raise ValueError("CNN and attention references use different feature code")
    attention_script = Path(__file__).resolve().with_name(
        "train_temporal_attention_engineered.py"
    )
    if attention.get("attention_script_sha256") != sha256(attention_script):
        raise ValueError("Attention code differs from its saved reference")
    if sha256(attention_scaling_path) != sha256(args.cnn_model_dir / "preprocessing.npz"):
        raise ValueError("CNN and attention references use different preprocessing")
    for key in ("classes", "window_start", "feature_names", "numeric_columns",
                "soil_columns", "auxiliary_count", "train_stands", "validation_stands"):
        if attention.get(key) != cnn.get(key):
            raise ValueError(f"CNN and attention references disagree on {key}")
    classes = cnn["classes"]
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    with np.load(args.data, allow_pickle=False) as data:
        required = {"X", "id", "split", "target", "subregion",
                    "window_start", "feature_names", "class_names"}
        if not required.issubset(data.files):
            parser.error(f"Dataset lacks: {sorted(required - set(data.files))}")
        raw = data["X"]
        ids = data["id"].astype(np.int64)
        split = data["split"]
        target = data["target"]
        subregion = data["subregion"]
        dates = data["window_start"]
        feature_names = data["feature_names"]
        dataset_classes = data["class_names"]
    if raw.ndim != 3 or any(len(value) != len(raw)
                            for value in (ids, split, target, subregion)):
        parser.error("Expected one time series, ID, split, target and subregion per stand")
    if len(np.unique(ids)) != len(ids):
        parser.error("Dataset contains duplicate stand IDs")
    if raw.shape[1:] != (len(dates), len(feature_names)):
        parser.error("Time-series dimensions do not match dates and features")
    if ([str(value) for value in dates] != cnn["window_start"] or
            [str(value) for value in feature_names] != cnn["feature_names"] or
            [str(value) for value in dataset_classes] != classes):
        parser.error("Input schema differs from the frozen references")

    height = read_aux_table(args.height)
    soil = read_aux_table(args.soil)
    shared = np.isin(ids, height.index.to_numpy()) & np.isin(ids, soil.index.to_numpy())
    train_rows = np.flatnonzero(shared & (split == "train"))
    val_rows = np.flatnonzero(shared & (split == "val"))
    test_count = int((shared & (split == "test")).sum())
    if (len(train_rows) != cnn["train_stands"] or
            len(val_rows) != cnn["validation_stands"]):
        parser.error("Training or validation cohort differs from the references")
    if int(shared.sum()) != len(train_rows) + len(val_rows) + test_count:
        parser.error("Shared cohort contains an unrecognized split")
    rows = np.concatenate((train_rows, val_rows))
    count_train = len(train_rows)
    label_index = {name: index for index, name in enumerate(classes)}
    if set(target[train_rows]) != set(classes):
        parser.error("Training cohort lacks a class from the references")
    try:
        labels = torch.tensor([label_index[name] for name in target[rows]],
                              dtype=torch.long)
    except KeyError as error:
        parser.error(f"Target absent from saved class order: {error}")
    y_train, y_val = labels[:count_train], labels[count_train:]
    cohort_raw = raw[rows]
    cohort_ids = ids[rows]
    del raw
    print(f"Shared stands: {int(shared.sum()):,}/{len(ids):,} "
          f"(train {count_train:,}, val {len(val_rows):,}, "
          f"test {test_count:,} excluded from scoring)", flush=True)
    print(f"Frozen CNN validation: accuracy {cnn['validation_accuracy']:.3f}; "
          f"macro F1 {cnn['validation_macro_f1']:.3f}", flush=True)
    print(f"Frozen Transformer validation: accuracy "
          f"{attention['validation_accuracy']:.3f}; "
          f"macro F1 {attention['validation_macro_f1']:.3f}", flush=True)

    prep_start = time.perf_counter()
    engineered = build_engineered_features(cohort_raw, cohort_ids,
                                            dates, feature_names, height, soil)
    auxiliary = transform_engineered(engineered, engineered_state)
    if auxiliary.shape[1] != cnn["auxiliary_count"]:
        raise ValueError("Engineered feature count differs from the references")
    sequence_train = transform_temporal(cohort_raw[:count_train], temporal_state)
    sequence_val = transform_temporal(cohort_raw[count_train:], temporal_state)
    auxiliary_train = auxiliary[:count_train]
    auxiliary_val = auxiliary[count_train:]
    observed_windows = sequence_val[:, -2, :].sum(dim=1).numpy().astype(np.int64)
    del engineered, cohort_raw, height, soil, auxiliary
    print(f"Prepared identical scaled inputs in {time.perf_counter() - prep_start:.1f}s",
          flush=True)

    torch.manual_seed(cnn["seed"])
    model = TemporalGRUFusion(
        feature_count=len(feature_names), auxiliary_count=auxiliary_train.shape[1],
        class_count=len(classes), window_count=len(dates), hidden=32,
    )
    weights = torch.ones(len(classes), dtype=torch.float32)
    weights[label_index["LM"]] = cnn["lm_weight"]
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    order_rng = torch.Generator().manual_seed(cnn["seed"])
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    train_start = time.perf_counter()
    print(f"GRU model: bidirectional, hidden 32, one layer; "
          f"at most {args.epochs} epochs", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(count_train, generator=order_rng)
        for batch in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(sequence_train[batch], auxiliary_train[batch]),
                             y_train[batch])
            loss.backward()
            optimizer.step()
        predicted = predict(model, sequence_val, auxiliary_val, args.batch_size)
        score = f1_score(y_val.numpy(), predicted, labels=np.arange(len(classes)),
                         average="macro", zero_division=0)
        accuracy = accuracy_score(y_val.numpy(), predicted)
        print(f"GRU epoch {epoch:2d}: accuracy {accuracy:.3f}, "
              f"macro F1 {score:.3f}", flush=True)
        if score > best_f1 + 1e-4:
            best_f1 = score
            best_epoch = epoch
            best_state = {key: value.detach().clone()
                          for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("No valid validation checkpoint was selected")
    model.load_state_dict(best_state)
    predicted = predict(model, sequence_val, auxiliary_val, args.batch_size)
    actual = y_val.numpy()
    accuracy = float(accuracy_score(actual, predicted))
    macro_f1 = float(f1_score(actual, predicted, labels=np.arange(len(classes)),
                              average="macro", zero_division=0))
    class_report = classification_report(actual, predicted,
                                         labels=np.arange(len(classes)),
                                         target_names=classes, zero_division=0)
    confusion = confusion_matrix(actual, predicted,
                                 labels=np.arange(len(classes))).tolist()
    elapsed = time.perf_counter() - train_start
    print(f"\nBest validation epoch: {best_epoch}; training {elapsed:.1f}s")
    print(f"GRU validation: accuracy {accuracy:.3f}; macro F1 {macro_f1:.3f}")
    print(f"Difference from frozen Transformer: accuracy "
          f"{accuracy - attention['validation_accuracy']:+.3f}; "
          f"macro F1 {macro_f1 - attention['validation_macro_f1']:+.3f}")
    print(class_report)
    print("Validation confusion matrix (rows=actual, columns=predicted):")
    print("species," + ",".join(classes))
    for name, row in zip(classes, confusion):
        print(f"{name}," + ",".join(str(value) for value in row))
    window_group = np.where(observed_windows < 10, "1-9",
                            np.where(observed_windows < 20, "10-19",
                                     np.where(observed_windows < 30, "20-29", "30-36")))
    by_subregion = group_accuracy(subregion[val_rows], actual, predicted)
    by_windows = group_accuracy(window_group, actual, predicted)
    print("Validation accuracy by subregion:")
    for row in by_subregion:
        print(f"{row['group']}: {row['stands']:,} stands, accuracy {row['accuracy']:.3f}")
    print("Validation accuracy by observed windows:")
    for row in by_windows:
        print(f"{row['group']}: {row['stands']:,} stands, accuracy {row['accuracy']:.3f}")

    training = {"seed": cnn["seed"], "epochs_max": args.epochs,
                "patience": args.patience, "batch_size": args.batch_size,
                "learning_rate": 0.001, "weight_decay": 0.001,
                "lm_weight": cnn["lm_weight"], "best_epoch": best_epoch,
                "seconds": elapsed}
    architecture = {"hidden": 32, "layers": 1, "bidirectional": True,
                    "calendar": "included per observed window",
                    "missing_windows": "removed before packing",
                    "pooling": "observed mean and max"}
    report = {
        "model": "TemporalGRUFusion",
        "cohort": {"train": count_train, "validation": len(val_rows),
                   "test_not_scored": test_count},
        "training": training, "architecture": architecture,
        "cnn_reference": {"accuracy": cnn["validation_accuracy"],
                          "macro_f1": cnn["validation_macro_f1"]},
        "transformer_reference": {"accuracy": attention["validation_accuracy"],
                                  "macro_f1": attention["validation_macro_f1"]},
        "validation": {"accuracy": accuracy, "macro_f1": macro_f1,
                       "accuracy_delta_from_transformer":
                           accuracy - attention["validation_accuracy"],
                       "macro_f1_delta_from_transformer":
                           macro_f1 - attention["validation_macro_f1"],
                       "classification_report": class_report,
                       "confusion_matrix": confusion,
                       "by_subregion": by_subregion,
                       "by_observed_windows": by_windows},
    }
    manifest = {
        "format_version": 1, "model": "TemporalGRUFusion",
        "classes": classes,
        "window_start": cnn["window_start"],
        "feature_names": cnn["feature_names"],
        "numeric_columns": cnn["numeric_columns"],
        "soil_columns": cnn["soil_columns"],
        "auxiliary_count": cnn["auxiliary_count"],
        "train_stands": count_train, "validation_stands": len(val_rows),
        "source_sha256": cnn["source_sha256"],
        "gru_script_sha256": sha256(Path(__file__).resolve()),
        "training": training, "architecture": architecture,
        "validation_accuracy": accuracy, "validation_macro_f1": macro_f1,
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temp:
        staged = Path(temp) / "gru_bundle"
        staged.mkdir()
        torch.save(model.state_dict(), staged / "model.pt")
        shutil.copyfile(args.cnn_model_dir / "preprocessing.npz",
                        staged / "preprocessing.npz")
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                              encoding="utf-8")
        (staged / "metrics.json").write_text(json.dumps(report, indent=2) + "\n",
                                             encoding="utf-8")
        if args.output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {args.output_dir}")
        staged.replace(args.output_dir)
    print(f"Saved GRU checkpoint and metrics: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
