"""Compare a small temporal-attention model with the frozen combined CNN.

Both models use the same 2025 train/validation stands, Sentinel-2 measurements,
engineered features and training-fitted preprocessing. The CNN's recorded
validation result is loaded from its bundle; it is not retrained. The test
split is never scored here.

From the repository root:
    python -u scripts/train_temporal_attention_engineered.py \
        --cnn-model-dir outputs/combined_cnn_seed42 \
        --output-dir outputs/temporal_attention_seed42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn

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


class TemporalAttentionFusion(nn.Module):
    """Attend across observed 10-day windows, then append stand features."""

    def __init__(self, feature_count: int, auxiliary_count: int,
                 class_count: int, window_count: int, width: int = 32,
                 heads: int = 4, layers: int = 1) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("Attention width must be divisible by head count")
        if width % 2:
            raise ValueError("Sinusoidal positions require an even width")
        self.feature_count = feature_count
        self.window_count = window_count
        self.input_projection = nn.Linear(feature_count, width)
        position = torch.arange(window_count, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, width, 2, dtype=torch.float32)
                              * (-math.log(10000.0) / width))
        encoding = torch.zeros(window_count, width)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("position", encoding.unsqueeze(0))
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers,
                                             enable_nested_tensor=False)
        self.classifier = nn.Sequential(
            nn.Linear(width * 2 + auxiliary_count, width),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(width, class_count),
        )

    def forward(self, sequence: torch.Tensor, auxiliary: torch.Tensor) -> torch.Tensor:
        if sequence.shape[1] != self.feature_count + 2 or sequence.shape[2] != self.window_count:
            raise ValueError("Temporal input differs from the training schema")
        observed = sequence[:, -2, :] > 0.5
        if not observed.any(dim=1).all():
            raise ValueError("A stand has no observed windows")
        spectral = sequence[:, :self.feature_count, :].transpose(1, 2)
        tokens = self.input_projection(spectral) + self.position
        encoded = self.encoder(tokens, src_key_padding_mask=~observed)
        mean = (encoded * observed.unsqueeze(-1)).sum(dim=1) / observed.sum(
            dim=1, keepdim=True
        ).clamp(min=1)
        maximum = encoded.masked_fill(~observed.unsqueeze(-1), -1e4).amax(dim=1)
        return self.classifier(torch.cat((mean, maximum, auxiliary), dim=1))


def predict(model: nn.Module, sequence: torch.Tensor,
            auxiliary: torch.Tensor, batch_size: int) -> np.ndarray:
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(sequence), batch_size):
            end = start + batch_size
            parts.append(model(sequence[start:end], auxiliary[start:end])
                         .argmax(dim=1).numpy())
    return np.concatenate(parts)


def group_accuracy(names: np.ndarray, actual: np.ndarray,
                   predicted: np.ndarray) -> list[dict]:
    summary = []
    for name in sorted(set(names)):
        mask = names == name
        summary.append({"group": str(name), "stands": int(mask.sum()),
                        "accuracy": float(accuracy_score(actual[mask], predicted[mask]))})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cnn-model-dir", type=Path,
                        default=ROOT / "outputs/combined_cnn_seed42")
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

    reference, temporal_state, engineered_state = load_bundle(args.cnn_model_dir)
    classes = reference["classes"]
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
    if ([str(value) for value in dates] != reference["window_start"] or
            [str(value) for value in feature_names] != reference["feature_names"] or
            [str(value) for value in dataset_classes] != classes):
        parser.error("Input schema differs from the frozen CNN's schema")

    height = read_aux_table(args.height)
    soil = read_aux_table(args.soil)
    shared = np.isin(ids, height.index.to_numpy()) & np.isin(ids, soil.index.to_numpy())
    train_rows = np.flatnonzero(shared & (split == "train"))
    val_rows = np.flatnonzero(shared & (split == "val"))
    test_count = int((shared & (split == "test")).sum())
    if (len(train_rows) != reference["train_stands"] or
            len(val_rows) != reference["validation_stands"]):
        parser.error("Training or validation cohort differs from the frozen CNN")
    if int(shared.sum()) != len(train_rows) + len(val_rows) + test_count:
        parser.error("Shared cohort contains an unrecognized split")
    rows = np.concatenate((train_rows, val_rows))
    count_train = len(train_rows)
    label_index = {name: index for index, name in enumerate(classes)}
    if set(target[train_rows]) != set(classes):
        parser.error("Training cohort lacks a class from the CNN")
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
    print(f"Frozen combined CNN validation: accuracy "
          f"{reference['validation_accuracy']:.3f}; "
          f"macro F1 {reference['validation_macro_f1']:.3f}", flush=True)

    prep_start = time.perf_counter()
    engineered = build_engineered_features(cohort_raw, cohort_ids,
                                            dates, feature_names, height, soil)
    auxiliary = transform_engineered(engineered, engineered_state)
    if auxiliary.shape[1] != reference["auxiliary_count"]:
        raise ValueError("Engineered feature count differs from the frozen CNN")
    sequence_train = transform_temporal(cohort_raw[:count_train], temporal_state)
    sequence_val = transform_temporal(cohort_raw[count_train:], temporal_state)
    auxiliary_train = auxiliary[:count_train]
    auxiliary_val = auxiliary[count_train:]
    observed_windows = sequence_val[:, -2, :].sum(dim=1).numpy().astype(np.int64)
    del engineered, cohort_raw, height, soil, auxiliary
    print(f"Prepared identical scaled inputs in {time.perf_counter() - prep_start:.1f}s",
          flush=True)

    torch.manual_seed(reference["seed"])
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = TemporalAttentionFusion(
        feature_count=len(feature_names), auxiliary_count=auxiliary_train.shape[1],
        class_count=len(classes), window_count=len(dates),
    )
    weights = torch.ones(len(classes), dtype=torch.float32)
    weights[label_index["LM"]] = reference["lm_weight"]
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    order_rng = torch.Generator().manual_seed(reference["seed"])
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    train_start = time.perf_counter()
    print(f"Attention model: width 32, heads 4, layers 1; "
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
        print(f"Attention epoch {epoch:2d}: accuracy {accuracy:.3f}, "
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
    print(f"Attention validation: accuracy {accuracy:.3f}; macro F1 {macro_f1:.3f}")
    print(f"Difference from frozen CNN: accuracy "
          f"{accuracy - reference['validation_accuracy']:+.3f}; "
          f"macro F1 {macro_f1 - reference['validation_macro_f1']:+.3f}")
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

    report = {
        "model": "TemporalAttentionFusion",
        "cohort": {"train": count_train, "validation": len(val_rows),
                   "test_not_scored": test_count},
        "training": {"seed": reference["seed"], "epochs_max": args.epochs,
                     "patience": args.patience, "batch_size": args.batch_size,
                     "learning_rate": 0.001, "weight_decay": 0.001,
                     "lm_weight": reference["lm_weight"],
                     "best_epoch": best_epoch, "seconds": elapsed},
        "architecture": {"width": 32, "heads": 4, "layers": 1,
                         "position": "fixed sinusoidal", "pooling": "observed mean and max"},
        "cnn_reference": {"accuracy": reference["validation_accuracy"],
                          "macro_f1": reference["validation_macro_f1"]},
        "validation": {"accuracy": accuracy, "macro_f1": macro_f1,
                       "accuracy_delta": accuracy - reference["validation_accuracy"],
                       "macro_f1_delta": macro_f1 - reference["validation_macro_f1"],
                       "classification_report": class_report,
                       "confusion_matrix": confusion,
                       "by_subregion": by_subregion,
                       "by_observed_windows": by_windows},
    }
    source = Path(__file__).resolve()
    model_manifest = {
        "format_version": 1, "model": "TemporalAttentionFusion",
        "classes": classes,
        "window_start": reference["window_start"],
        "feature_names": reference["feature_names"],
        "numeric_columns": reference["numeric_columns"],
        "soil_columns": reference["soil_columns"],
        "auxiliary_count": reference["auxiliary_count"],
        "train_stands": count_train, "validation_stands": len(val_rows),
        "source_sha256": reference["source_sha256"],
        "attention_script_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "training": report["training"], "architecture": report["architecture"],
        "validation_accuracy": accuracy, "validation_macro_f1": macro_f1,
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temp:
        staged = Path(temp) / "attention_bundle"
        staged.mkdir()
        torch.save(model.state_dict(), staged / "model.pt")
        shutil.copyfile(args.cnn_model_dir / "preprocessing.npz",
                        staged / "preprocessing.npz")
        (staged / "manifest.json").write_text(json.dumps(model_manifest, indent=2) + "\n",
                                              encoding="utf-8")
        (staged / "metrics.json").write_text(json.dumps(report, indent=2) + "\n",
                                             encoding="utf-8")
        if args.output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {args.output_dir}")
        staged.replace(args.output_dir)
    print(f"Saved attention checkpoint and metrics: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
