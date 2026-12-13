"""Compare Sentinel-2-only and engineered-feature CNNs on the same old stands.

This adapts the team's 2022 feature formulas to the available 44,083-stand NPZ,
joins the newer canopy/elevation/soil tables by stand ID, and retains only stands
present in both tables. Both variants use the same train and validation stands.
The test split is not scored. Use --export-dir to save the selected combined
model and both train-fitted preprocessors for later predictions.

From the repository root:
    python scripts/compare_temporal_cnn_engineered.py
    python scripts/compare_temporal_cnn_engineered.py --export-dir outputs/combined_cnn_seed42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch import nn

from prepare_metsaregister_2022_features import (
    TS_FEATURE_COLS,
    add_species_signature_features,
    encode_aux,
    read_aux_table,
    seasonal_means,
)
from train_temporal_cnn import TemporalCNN, prepare_features


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/intermediate/sentinel2_10day_stand_species.npz"
DEFAULT_HEIGHT = ROOT / "data/intermediate/metsaregister_2022_stand_height_features.parquet"
DEFAULT_SOIL = ROOT / "data/intermediate/metsaregister_2022_stand_soil_features.parquet"
SOURCE_FILES = (
    "compare_temporal_cnn_engineered.py",
    "prepare_metsaregister_2022_features.py",
    "train_temporal_cnn.py",
)


def source_hashes() -> dict[str, str]:
    """Record the feature-building and model code used for this bundle."""
    scripts = Path(__file__).resolve().parent
    return {name: hashlib.sha256((scripts / name).read_bytes()).hexdigest()
            for name in SOURCE_FILES}


class FusionCNN(TemporalCNN):
    """Use the same temporal encoder and append engineered stand features."""

    def __init__(self, feature_count: int, class_count: int,
                 channels: int, auxiliary_count: int) -> None:
        super().__init__(feature_count, class_count, channels, architecture="baseline")
        self.classifier = nn.Sequential(
            nn.Linear(channels * 2 + auxiliary_count, channels),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(channels, class_count),
        )

    def forward(self, sequence: torch.Tensor, auxiliary: torch.Tensor) -> torch.Tensor:
        observed = sequence[:, -2:-1, :]
        hidden = self.features(sequence)
        mean = (hidden * observed).sum(dim=-1) / observed.sum(dim=-1).clamp(min=1)
        maximum = hidden.masked_fill(observed == 0, -1e4).amax(dim=-1)
        return self.classifier(torch.cat((mean, maximum, auxiliary), dim=1))


def build_engineered_features(raw: np.ndarray, ids: np.ndarray,
                              window_start: np.ndarray, feature_names: np.ndarray,
                              height: pd.DataFrame, soil: pd.DataFrame) -> pd.DataFrame:
    """Apply the teammate's feature functions to the available older NPZ."""
    lookup = {name: position for position, name in enumerate(feature_names)}
    missing = set(TS_FEATURE_COLS) - set(lookup)
    if missing:
        raise ValueError(f"Sentinel-2 input lacks mean features: {sorted(missing)}")
    positions = [lookup[name] for name in TS_FEATURE_COLS]
    columns = [f"{name}_{date.replace('-', '_')}"
               for date in window_start for name in TS_FEATURE_COLS]
    sentinel = pd.DataFrame(raw[:, :, positions].reshape(len(raw), -1),
                            columns=columns)
    auxiliary = encode_aux(height, soil, ids)
    combined = pd.concat((sentinel, auxiliary), axis=1)
    signatures = add_species_signature_features(combined).iloc[:, combined.shape[1]:]
    seasons = seasonal_means(sentinel)
    engineered = pd.concat((auxiliary, signatures, seasons), axis=1)
    if not engineered.columns.is_unique:
        raise ValueError("Engineered feature names are not unique")
    return engineered


def scale_engineered(frame: pd.DataFrame, train_count: int
                     ) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Fit clipping, scaling and soil categories on training stands only."""
    soil_columns = [name for name in frame if name.startswith("soil_type_")]
    numeric_columns = [name for name in frame if name not in soil_columns]
    numeric = frame[numeric_columns].to_numpy(dtype=np.float32, copy=True)
    numeric[~np.isfinite(numeric)] = np.nan
    usable = np.isfinite(numeric[:train_count]).any(axis=0)
    numeric = numeric[:, usable]
    if numeric.shape[1] == 0:
        raise ValueError("No engineered numeric features are observed in training")
    lower, p25, median, p75, upper = np.nanpercentile(
        numeric[:train_count], [1, 25, 50, 75, 99], axis=0
    )
    spread = np.where(p75 > p25, p75 - p25, np.maximum(upper - lower, 1.0))
    missing_values = (~np.isfinite(numeric)).astype(np.float32)
    scaled = (np.clip(numeric, lower, upper) - median) / spread
    scaled = np.clip(np.nan_to_num(scaled, nan=0.0), -5, 5).astype(np.float32)

    soil_values = frame[soil_columns].to_numpy(dtype=np.float32)
    # Categories seen only in validation cannot define a training feature.
    soil_active = soil_values[:train_count].any(axis=0)
    soil_values = soil_values[:, soil_active]
    inputs = np.ascontiguousarray(
        np.concatenate((scaled, missing_values, soil_values), axis=1)
    )
    state = {
        "numeric_columns": list(np.asarray(numeric_columns)[usable]),
        "soil_columns": list(np.asarray(soil_columns)[soil_active]),
        "lower": lower,
        "median": median,
        "upper": upper,
        "spread": spread,
    }
    return (torch.from_numpy(inputs[:train_count]),
            torch.from_numpy(inputs[train_count:]),
            state)


def transform_engineered(frame: pd.DataFrame, state: dict) -> torch.Tensor:
    """Apply saved training statistics and soil-category order."""
    numeric = frame.reindex(columns=state["numeric_columns"]).to_numpy(
        dtype=np.float32, copy=True
    )
    numeric[~np.isfinite(numeric)] = np.nan
    missing_values = (~np.isfinite(numeric)).astype(np.float32)
    scaled = (np.clip(numeric, state["lower"], state["upper"])
              - state["median"]) / state["spread"]
    scaled = np.clip(np.nan_to_num(scaled, nan=0.0), -5, 5).astype(np.float32)
    soil_values = frame.reindex(columns=state["soil_columns"], fill_value=0).to_numpy(
        dtype=np.float32
    )
    inputs = np.ascontiguousarray(
        np.concatenate((scaled, missing_values, soil_values), axis=1)
    )
    return torch.from_numpy(inputs)


def fit_temporal_state(train_raw: np.ndarray) -> dict:
    """Recover the exact quantiles used by train_temporal_cnn.prepare_features."""
    lower, p25, median, p75, upper = np.nanpercentile(
        train_raw, [1, 25, 50, 75, 99], axis=(0, 1)
    )
    return {"lower": lower, "median": median, "upper": upper,
            "spread": np.maximum(p75 - p25, 1e-6)}


def transform_temporal(raw: np.ndarray, state: dict) -> torch.Tensor:
    """Apply saved temporal scaling, observation mask and calendar positions."""
    finite = np.isfinite(raw)
    observed = finite.any(axis=2)
    if not np.array_equal(observed, finite.all(axis=2)):
        raise ValueError("Input contains a partially observed window")
    if not observed.any(axis=1).all():
        raise ValueError("Input contains a stand with no observed windows")
    observed = observed.astype(np.float32)
    scaled = (np.clip(raw, state["lower"], state["upper"])
              - state["median"]) / state["spread"]
    scaled = np.nan_to_num(scaled, nan=0.0).astype(np.float32)
    scaled = np.clip(scaled, -5, 5)
    calendar = np.broadcast_to(
        np.linspace(-1, 1, raw.shape[1], dtype=np.float32), observed.shape
    )
    channels = np.concatenate((scaled, observed[..., None], calendar[..., None]), axis=2)
    return torch.from_numpy(np.ascontiguousarray(channels.transpose(0, 2, 1)))


def predict(model: nn.Module, sequence: torch.Tensor, auxiliary: torch.Tensor | None,
            batch_size: int) -> np.ndarray:
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(sequence), batch_size):
            end = start + batch_size
            logits = (model(sequence[start:end]) if auxiliary is None else
                      model(sequence[start:end], auxiliary[start:end]))
            parts.append(logits.argmax(dim=1).numpy())
    return np.concatenate(parts)


def train_variant(name: str, sequence_train: torch.Tensor, sequence_val: torch.Tensor,
                  y_train: torch.Tensor, y_val: torch.Tensor, classes: np.ndarray,
                  auxiliary_train: torch.Tensor | None,
                  auxiliary_val: torch.Tensor | None,
                  args: argparse.Namespace) -> tuple[dict, nn.Module]:
    torch.manual_seed(args.seed)
    if auxiliary_train is None:
        model = TemporalCNN(sequence_train.shape[1] - 2, len(classes), args.channels,
                            architecture="baseline")
    else:
        model = FusionCNN(sequence_train.shape[1] - 2, len(classes), args.channels,
                          auxiliary_train.shape[1])
    class_index = {label: i for i, label in enumerate(classes)}
    if "LM" not in class_index:
        raise ValueError("Expected LM among the seven target classes")
    weights = torch.ones(len(classes), dtype=torch.float32)
    weights[class_index["LM"]] = args.lm_weight
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    order_rng = torch.Generator().manual_seed(args.seed)
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    start = time.perf_counter()
    print(f"\n{name}: training {len(y_train):,}, validating {len(y_val):,}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(sequence_train), generator=order_rng)
        for batch in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = (model(sequence_train[batch]) if auxiliary_train is None else
                      model(sequence_train[batch], auxiliary_train[batch]))
            loss = criterion(logits, y_train[batch])
            loss.backward()
            optimizer.step()
        predicted = predict(model, sequence_val, auxiliary_val, args.batch_size)
        score = f1_score(y_val.numpy(), predicted, labels=np.arange(len(classes)),
                         average="macro", zero_division=0)
        accuracy = accuracy_score(y_val.numpy(), predicted)
        print(f"{name} epoch {epoch:2d}: accuracy {accuracy:.3f}, "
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

    assert best_state is not None
    model.load_state_dict(best_state)
    predicted = predict(model, sequence_val, auxiliary_val, args.batch_size)
    accuracy = accuracy_score(y_val.numpy(), predicted)
    macro_f1 = f1_score(y_val.numpy(), predicted, labels=np.arange(len(classes)),
                        average="macro", zero_division=0)
    print(f"\n{name}: best epoch {best_epoch}, "
          f"training {time.perf_counter() - start:.1f}s")
    print(f"{name}: validation accuracy {accuracy:.3f}; macro F1 {macro_f1:.3f}")
    print(classification_report(y_val.numpy(), predicted,
                                labels=np.arange(len(classes)),
                                target_names=classes, zero_division=0))
    return {"accuracy": accuracy, "macro_f1": macro_f1, "epoch": best_epoch}, model


def save_bundle(output: Path, model: nn.Module, temporal_state: dict,
                engineered_state: dict, classes: np.ndarray,
                window_start: np.ndarray, feature_names: np.ndarray,
                auxiliary_count: int, train_count: int, val_count: int,
                result: dict, args: argparse.Namespace) -> None:
    """Write a complete, versioned inference bundle without overwriting one."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Model output already exists: {output}")
    manifest = {
        "format_version": 1,
        "model": "FusionCNN",
        "classes": [str(value) for value in classes],
        "window_start": [str(value) for value in window_start],
        "feature_names": [str(value) for value in feature_names],
        "numeric_columns": [str(value) for value in engineered_state["numeric_columns"]],
        "soil_columns": [str(value) for value in engineered_state["soil_columns"]],
        "channels": args.channels,
        "auxiliary_count": auxiliary_count,
        "seed": args.seed,
        "lm_weight": args.lm_weight,
        "best_epoch": result["epoch"],
        "validation_accuracy": result["accuracy"],
        "validation_macro_f1": result["macro_f1"],
        "train_stands": train_count,
        "validation_stands": val_count,
        "training_policy": "train split only; best checkpoint selected by validation macro F1",
        "feature_source": "prepare_metsaregister_2022_features.py adapted to old NPZ",
        "source_sha256": source_hashes(),
    }
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        torch.save(model.state_dict(), staged / "model.pt")
        np.savez_compressed(
            staged / "preprocessing.npz",
            temporal_lower=temporal_state["lower"],
            temporal_median=temporal_state["median"],
            temporal_upper=temporal_state["upper"],
            temporal_spread=temporal_state["spread"],
            engineered_lower=engineered_state["lower"],
            engineered_median=engineered_state["median"],
            engineered_upper=engineered_state["upper"],
            engineered_spread=engineered_state["spread"],
        )
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        staged.replace(output)
    print(f"Saved combined-model bundle: {output.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--height", type=Path, default=DEFAULT_HEIGHT)
    parser.add_argument("--soil", type=Path, default=DEFAULT_SOIL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--channels", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lm-weight", type=float, default=1.5)
    parser.add_argument("--export-dir", type=Path,
                        help="Save the selected combined model and preprocessing in a new directory")
    args = parser.parse_args()
    for name in ("epochs", "patience", "channels", "batch_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not np.isfinite(args.lm_weight) or args.lm_weight < 1:
        parser.error("--lm-weight must be a finite number at least 1.0")
    for path in (args.data, args.height, args.soil):
        if not path.is_file():
            parser.error(f"Input file not found: {path}")
    if args.export_dir is not None and args.export_dir.exists():
        parser.error(f"Model output directory already exists: {args.export_dir}")
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    height = read_aux_table(args.height)
    soil = read_aux_table(args.soil)
    with np.load(args.data, allow_pickle=False) as data:
        required = {"X", "id", "split", "target", "window_start", "feature_names", "class_names"}
        if not required.issubset(data.files):
            parser.error(f"Dataset lacks: {sorted(required - set(data.files))}")
        raw = data["X"]
        ids = data["id"].astype(np.int64)
        split = data["split"]
        target = data["target"]
        dates = data["window_start"]
        feature_names = data["feature_names"]
        classes = data["class_names"]
    if raw.ndim != 3 or len(raw) != len(ids) or len(raw) != len(split) or len(raw) != len(target):
        parser.error("Expected one time series, ID, split and target per stand")
    if len(np.unique(ids)) != len(ids):
        parser.error("Old dataset contains duplicate stand IDs")

    shared = np.isin(ids, height.index.to_numpy()) & np.isin(ids, soil.index.to_numpy())
    train_rows = np.flatnonzero(shared & (split == "train"))
    val_rows = np.flatnonzero(shared & (split == "val"))
    test_count = int((shared & (split == "test")).sum())
    if not len(train_rows) or not len(val_rows):
        parser.error("No shared training or validation stands")
    rows = np.concatenate((train_rows, val_rows))
    count_train = len(train_rows)
    labels = {name: i for i, name in enumerate(classes)}
    if set(target[train_rows]) != set(classes):
        parser.error("Shared training cohort does not contain all seven classes")
    y = torch.tensor([labels[name] for name in target[rows]], dtype=torch.long)
    y_train, y_val = y[:count_train], y[count_train:]
    cohort_raw = raw[rows]
    cohort_ids = ids[rows]
    del raw
    print(f"Shared stands: {int(shared.sum()):,}/{len(ids):,} "
          f"(train {count_train:,}, val {len(val_rows):,}, "
          f"test {test_count:,} excluded from scoring)", flush=True)
    print(f"Seven classes; seed {args.seed}; LM weight {args.lm_weight:g}; "
          f"at most {args.epochs} epochs", flush=True)

    start = time.perf_counter()
    engineered = build_engineered_features(cohort_raw, cohort_ids,
                                            dates, feature_names, height, soil)
    auxiliary_train, auxiliary_val, engineered_state = scale_engineered(
        engineered, count_train
    )
    temporal_state = (fit_temporal_state(cohort_raw[:count_train])
                      if args.export_dir is not None else None)
    sequence_train, sequence_val = prepare_features(
        cohort_raw[:count_train], cohort_raw[count_train:]
    )
    if args.export_dir is not None:
        assert temporal_state is not None
        if not torch.allclose(transform_temporal(cohort_raw[:count_train], temporal_state),
                              sequence_train, atol=1e-6):
            raise ValueError("Saved temporal preprocessing differs from training")
        if not torch.allclose(transform_temporal(cohort_raw[count_train:], temporal_state),
                              sequence_val, atol=1e-6):
            raise ValueError("Saved temporal validation preprocessing differs")
        check = transform_engineered(engineered, engineered_state)
        if not torch.allclose(check[:count_train], auxiliary_train, atol=1e-6):
            raise ValueError("Saved engineered preprocessing differs from training")
        if not torch.allclose(check[count_train:], auxiliary_val, atol=1e-6):
            raise ValueError("Saved engineered validation preprocessing differs")
    del engineered, height, soil
    del cohort_raw
    numeric_count = len(engineered_state["numeric_columns"])
    soil_count = len(engineered_state["soil_columns"])
    print(f"Engineered inputs: {numeric_count} numeric features + "
          f"{numeric_count} missing indicators + {soil_count} soil categories", flush=True)
    print(f"Prepared inputs in {time.perf_counter() - start:.1f}s", flush=True)

    base, _ = train_variant("Sentinel-2 only", sequence_train, sequence_val,
                            y_train, y_val, classes, None, None, args)
    combined, combined_model = train_variant(
        "Sentinel-2 + engineered", sequence_train, sequence_val,
        y_train, y_val, classes, auxiliary_train, auxiliary_val, args
    )
    print("\nPaired validation comparison on the same stands:")
    print(f"S2 only: accuracy {base['accuracy']:.3f}, macro F1 {base['macro_f1']:.3f}")
    print(f"S2 + engineered: accuracy {combined['accuracy']:.3f}, "
          f"macro F1 {combined['macro_f1']:.3f}")
    print(f"Difference: accuracy {combined['accuracy'] - base['accuracy']:+.3f}, "
          f"macro F1 {combined['macro_f1'] - base['macro_f1']:+.3f}")
    if args.export_dir is not None:
        assert temporal_state is not None
        save_bundle(args.export_dir, combined_model, temporal_state,
                    engineered_state, classes, dates, feature_names,
                    auxiliary_train.shape[1], count_train, len(val_rows),
                    combined, args)


if __name__ == "__main__":
    main()
