"""One-time paired test evaluation for the frozen 2025 combined CNN.

This retrains only the Sentinel-2-only comparator on the same auxiliary-overlap
train/validation cohort, selects its best epoch by validation macro F1, and
then scores it and the saved combined model on the same test stands.
Test labels are not consulted until both models and preprocessing are fixed.

From the repository root:
    python -u scripts/evaluate_temporal_cnn_engineered_test.py \
        --model-dir outputs/combined_cnn_seed42 \
        --output-dir outputs/paired_test_seed42
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from compare_temporal_cnn_engineered import (
    DEFAULT_DATA,
    DEFAULT_HEIGHT,
    DEFAULT_SOIL,
    FusionCNN,
    build_engineered_features,
    predict,
    train_variant,
    transform_engineered,
    transform_temporal,
)
from predict_temporal_cnn_engineered import load_bundle
from prepare_metsaregister_2022_features import read_aux_table


def metrics(actual: np.ndarray, predicted: np.ndarray, classes: list[str]) -> dict:
    indexes = np.arange(len(classes))
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=indexes,
                                   average="macro", zero_division=0)),
        "per_class": classification_report(actual, predicted, labels=indexes,
                                            target_names=classes, zero_division=0,
                                            output_dict=True),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=indexes).tolist(),
    }


def print_metrics(name: str, result: dict, classes: list[str]) -> None:
    print(f"\n{name}: accuracy {result['accuracy']:.3f}; "
          f"macro F1 {result['macro_f1']:.3f}")
    print("               precision    recall  f1-score   support")
    for label in classes:
        row = result["per_class"][label]
        print(f"{label:>14} {row['precision']:10.2f} {row['recall']:9.2f} "
              f"{row['f1-score']:9.2f} {row['support']:9.0f}")
    print("Confusion matrix (rows=actual, columns=predicted):")
    print("species," + ",".join(classes))
    for label, row in zip(classes, result["confusion_matrix"]):
        print(f"{label}," + ",".join(str(value) for value in row))


def group_results(group_names: np.ndarray, actual: np.ndarray,
                  baseline: np.ndarray, combined: np.ndarray) -> list[dict]:
    results = []
    for name in sorted(set(group_names)):
        mask = group_names == name
        results.append({
            "group": str(name),
            "stands": int(mask.sum()),
            "s2_accuracy": float(accuracy_score(actual[mask], baseline[mask])),
            "combined_accuracy": float(accuracy_score(actual[mask], combined[mask])),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--height", type=Path, default=DEFAULT_HEIGHT)
    parser.add_argument("--soil", type=Path, default=DEFAULT_SOIL)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Evaluation output directory already exists: {args.output_dir}")
    for path in (args.data, args.height, args.soil):
        if not path.is_file():
            parser.error(f"Input file not found: {path}")
    manifest, temporal_state, engineered_state = load_bundle(args.model_dir)
    classes = manifest["classes"]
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
    if ([str(value) for value in dates] != manifest["window_start"] or
            [str(value) for value in feature_names] != manifest["feature_names"] or
            [str(value) for value in dataset_classes] != classes):
        parser.error("Dataset window, feature or class order differs from the saved model")

    height = read_aux_table(args.height)
    soil = read_aux_table(args.soil)
    shared = np.isin(ids, height.index.to_numpy()) & np.isin(ids, soil.index.to_numpy())
    train_rows = np.flatnonzero(shared & (split == "train"))
    val_rows = np.flatnonzero(shared & (split == "val"))
    test_rows = np.flatnonzero(shared & (split == "test"))
    if (len(train_rows) != manifest["train_stands"] or
            len(val_rows) != manifest["validation_stands"] or not len(test_rows)):
        parser.error("Auxiliary-overlap split differs from the exported model's cohort")
    if int(shared.sum()) != len(train_rows) + len(val_rows) + len(test_rows):
        parser.error("Shared cohort contains an unrecognized split")
    label_index = {name: index for index, name in enumerate(classes)}
    try:
        train_labels = torch.tensor([label_index[name] for name in target[train_rows]],
                                    dtype=torch.long)
        val_labels = torch.tensor([label_index[name] for name in target[val_rows]],
                                  dtype=torch.long)
    except KeyError as error:
        parser.error(f"Target absent from saved class order: {error}")
    print(f"Paired cohort: train {len(train_rows):,}; validation {len(val_rows):,}; "
          f"test {len(test_rows):,}", flush=True)
    print(f"Frozen combined model: seed {manifest['seed']}, "
          f"best validation epoch {manifest['best_epoch']}", flush=True)

    sequence_train = transform_temporal(raw[train_rows], temporal_state)
    sequence_val = transform_temporal(raw[val_rows], temporal_state)
    sequence_test = transform_temporal(raw[test_rows], temporal_state)
    baseline_settings = argparse.Namespace(
        seed=manifest["seed"], channels=manifest["channels"],
        lm_weight=manifest["lm_weight"], epochs=45, patience=5, batch_size=512,
    )
    baseline_validation, baseline_model = train_variant(
        "Sentinel-2 only (paired comparator)", sequence_train, sequence_val,
        train_labels, val_labels, np.asarray(classes), None, None, baseline_settings
    )

    # Check the saved model against its recorded validation score before the test.
    val_engineered = build_engineered_features(raw[val_rows], ids[val_rows],
                                               dates, feature_names, height, soil)
    auxiliary_val = transform_engineered(val_engineered, engineered_state)
    del val_engineered
    if auxiliary_val.shape[1] != manifest["auxiliary_count"]:
        raise ValueError("Engineered validation feature count differs from model")
    combined_model = FusionCNN(len(feature_names), len(classes), manifest["channels"],
                               manifest["auxiliary_count"])
    combined_model.load_state_dict(torch.load(args.model_dir / "model.pt",
                                              map_location="cpu", weights_only=True))
    combined_val_pred = predict(combined_model, sequence_val, auxiliary_val, 512)
    combined_validation = metrics(val_labels.numpy(), combined_val_pred, classes)
    for key, saved_key in (("accuracy", "validation_accuracy"),
                           ("macro_f1", "validation_macro_f1")):
        if abs(combined_validation[key] - manifest[saved_key]) > 1e-6:
            raise ValueError(f"Saved combined model does not reproduce validation {key}")
    print("Saved combined model reproduces recorded validation metrics.", flush=True)

    # Only now construct test auxiliary inputs and score the fixed models.
    test_engineered = build_engineered_features(raw[test_rows], ids[test_rows],
                                                dates, feature_names, height, soil)
    auxiliary_test = transform_engineered(test_engineered, engineered_state)
    del test_engineered, raw, height, soil
    if auxiliary_test.shape[1] != manifest["auxiliary_count"]:
        raise ValueError("Engineered test feature count differs from model")
    baseline_pred = predict(baseline_model, sequence_test, None, 512)
    combined_pred = predict(combined_model, sequence_test, auxiliary_test, 512)
    # Test targets enter only after both predictions are fixed.
    test_labels = np.asarray([label_index[name] for name in target[test_rows]],
                             dtype=np.int64)
    baseline_test = metrics(test_labels, baseline_pred, classes)
    combined_test = metrics(test_labels, combined_pred, classes)
    print_metrics("Sentinel-2 only test", baseline_test, classes)
    print_metrics("Sentinel-2 + engineered test", combined_test, classes)
    print("\nPaired test difference (combined minus S2 only): "
          f"accuracy {combined_test['accuracy'] - baseline_test['accuracy']:+.3f}; "
          f"macro F1 {combined_test['macro_f1'] - baseline_test['macro_f1']:+.3f}")

    # The transformed array fills missing windows, so use its observation channel.
    observed_windows = sequence_test[:, -2, :].sum(dim=1).numpy().astype(np.int64)
    observed_group = np.where(observed_windows < 10, "1-9",
                              np.where(observed_windows < 20, "10-19",
                                       np.where(observed_windows < 30, "20-29", "30-36")))
    by_subregion = group_results(subregion[test_rows], test_labels,
                                 baseline_pred, combined_pred)
    by_windows = group_results(observed_group, test_labels,
                               baseline_pred, combined_pred)
    print("\nTest accuracy by subregion:")
    for row in by_subregion:
        print(f"{row['group']}: {row['stands']:,} stands; "
              f"S2 {row['s2_accuracy']:.3f}; combined {row['combined_accuracy']:.3f}")
    print("\nTest accuracy by observed windows:")
    for row in by_windows:
        print(f"{row['group']}: {row['stands']:,} stands; "
              f"S2 {row['s2_accuracy']:.3f}; combined {row['combined_accuracy']:.3f}")

    report = {
        "cohort": {"train": len(train_rows), "validation": len(val_rows),
                   "test": len(test_rows)},
        "classes": classes,
        "baseline_training": {"seed": baseline_settings.seed,
                              "epochs_max": baseline_settings.epochs,
                              "patience": baseline_settings.patience,
                              "batch_size": baseline_settings.batch_size,
                              "lm_weight": baseline_settings.lm_weight},
        "baseline_validation": baseline_validation,
        "combined_validation": {"accuracy": combined_validation["accuracy"],
                                "macro_f1": combined_validation["macro_f1"],
                                "best_epoch": manifest["best_epoch"]},
        "test": {"s2_only": baseline_test, "combined": combined_test,
                 "accuracy_delta": combined_test["accuracy"] - baseline_test["accuracy"],
                 "macro_f1_delta": combined_test["macro_f1"] - baseline_test["macro_f1"]},
        "test_by_subregion": by_subregion,
        "test_by_observed_windows": by_windows,
    }
    predictions = pd.DataFrame({
        "id": ids[test_rows],
        "target": target[test_rows],
        "s2_only_prediction": np.asarray(classes)[baseline_pred],
        "combined_prediction": np.asarray(classes)[combined_pred],
        "subregion": subregion[test_rows],
        "observed_windows": observed_windows,
    })
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temp:
        staged = Path(temp) / "paired_test"
        staged.mkdir()
        (staged / "metrics.json").write_text(json.dumps(report, indent=2) + "\n",
                                              encoding="utf-8")
        predictions.to_csv(staged / "predictions.csv", index=False)
        if args.output_dir.exists():
            raise FileExistsError(f"Evaluation output exists: {args.output_dir}")
        staged.replace(args.output_dir)
    print(f"\nSaved paired test report: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
