"""Score the frozen attention model on the existing paired 2025 test cohort.

No model is trained. The saved attention checkpoint is checked against its
validation result, then scored on the same test IDs as the earlier CNN and
Sentinel-2-only evaluation. The existing predictions and metrics are verified
before the paired comparison is reported.

From the repository root:
    python -u scripts/evaluate_temporal_attention_test.py \
        --output-dir outputs/temporal_attention_test_seed42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score

from compare_temporal_cnn_engineered import (
    DEFAULT_DATA,
    DEFAULT_HEIGHT,
    DEFAULT_SOIL,
    ROOT,
    build_engineered_features,
    transform_engineered,
    transform_temporal,
)
from evaluate_temporal_cnn_engineered_test import metrics, print_metrics
from predict_temporal_cnn_engineered import load_bundle
from prepare_metsaregister_2022_features import read_aux_table
from train_temporal_attention_engineered import TemporalAttentionFusion, predict


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_results(groups: np.ndarray, actual: np.ndarray,
                  cnn: np.ndarray, attention: np.ndarray) -> list[dict]:
    result = []
    for name in sorted(set(groups)):
        mask = groups == name
        result.append({
            "group": str(name),
            "stands": int(mask.sum()),
            "cnn_accuracy": float(accuracy_score(actual[mask], cnn[mask])),
            "attention_accuracy": float(accuracy_score(actual[mask], attention[mask])),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attention-model-dir", type=Path,
                        default=ROOT / "outputs/temporal_attention_seed42")
    parser.add_argument("--cnn-model-dir", type=Path,
                        default=ROOT / "outputs/combined_cnn_seed42")
    parser.add_argument("--cnn-evaluation-dir", type=Path,
                        default=ROOT / "outputs/paired_test_seed42")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--height", type=Path, default=DEFAULT_HEIGHT)
    parser.add_argument("--soil", type=Path, default=DEFAULT_SOIL)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output_dir.exists():
        parser.error(f"Evaluation output already exists: {args.output_dir}")
    for path in (args.data, args.height, args.soil):
        if not path.is_file():
            parser.error(f"Input file not found: {path}")
    attention_manifest_path = args.attention_model_dir / "manifest.json"
    attention_weights_path = args.attention_model_dir / "model.pt"
    attention_scaling_path = args.attention_model_dir / "preprocessing.npz"
    prior_metrics_path = args.cnn_evaluation_dir / "metrics.json"
    prior_predictions_path = args.cnn_evaluation_dir / "predictions.csv"
    for path in (attention_manifest_path, attention_weights_path,
                 attention_scaling_path, prior_metrics_path, prior_predictions_path):
        if not path.is_file():
            parser.error(f"Required saved artifact not found: {path}")

    cnn_manifest, temporal_state, engineered_state = load_bundle(args.cnn_model_dir)
    attention_manifest = json.loads(attention_manifest_path.read_text(encoding="utf-8"))
    if (attention_manifest.get("format_version") != 1 or
            attention_manifest.get("model") != "TemporalAttentionFusion"):
        raise ValueError("Unsupported attention-model bundle")
    if attention_manifest.get("source_sha256") != cnn_manifest["source_sha256"]:
        raise ValueError("Attention and CNN bundles use different feature-building code")
    current_source = Path(__file__).resolve().with_name(
        "train_temporal_attention_engineered.py"
    )
    if attention_manifest.get("attention_script_sha256") != sha256(current_source):
        raise ValueError("Attention-model code differs from the saved checkpoint")
    if sha256(attention_scaling_path) != sha256(args.cnn_model_dir / "preprocessing.npz"):
        raise ValueError("Attention and CNN bundles use different preprocessing")
    for key in ("classes", "window_start", "feature_names", "numeric_columns",
                "soil_columns", "auxiliary_count", "train_stands", "validation_stands"):
        if attention_manifest.get(key) != cnn_manifest.get(key):
            raise ValueError(f"Attention and CNN bundles disagree on {key}")
    classes = cnn_manifest["classes"]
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
    if ([str(value) for value in dates] != cnn_manifest["window_start"] or
            [str(value) for value in feature_names] != cnn_manifest["feature_names"] or
            [str(value) for value in dataset_classes] != classes):
        parser.error("Dataset schema differs from the saved models")

    height = read_aux_table(args.height)
    soil = read_aux_table(args.soil)
    shared = np.isin(ids, height.index.to_numpy()) & np.isin(ids, soil.index.to_numpy())
    train_rows = np.flatnonzero(shared & (split == "train"))
    val_rows = np.flatnonzero(shared & (split == "val"))
    test_rows = np.flatnonzero(shared & (split == "test"))
    if (len(train_rows) != cnn_manifest["train_stands"] or
            len(val_rows) != cnn_manifest["validation_stands"] or not len(test_rows)):
        parser.error("Auxiliary-overlap split differs from the frozen models")
    if int(shared.sum()) != len(train_rows) + len(val_rows) + len(test_rows):
        parser.error("Shared cohort contains an unrecognized split")
    print(f"Frozen cohort: train {len(train_rows):,}; validation {len(val_rows):,}; "
          f"test {len(test_rows):,}", flush=True)

    architecture = attention_manifest["architecture"]
    model = TemporalAttentionFusion(
        feature_count=len(feature_names),
        auxiliary_count=attention_manifest["auxiliary_count"],
        class_count=len(classes), window_count=len(dates),
        width=architecture["width"], heads=architecture["heads"],
        layers=architecture["layers"],
    )
    model.load_state_dict(torch.load(attention_weights_path, map_location="cpu",
                                     weights_only=True))
    model.eval()

    val_engineered = build_engineered_features(raw[val_rows], ids[val_rows],
                                               dates, feature_names, height, soil)
    auxiliary_val = transform_engineered(val_engineered, engineered_state)
    sequence_val = transform_temporal(raw[val_rows], temporal_state)
    if auxiliary_val.shape[1] != attention_manifest["auxiliary_count"]:
        raise ValueError("Validation auxiliary width differs from saved attention model")
    val_pred = predict(model, sequence_val, auxiliary_val, args.batch_size)
    label_index = {name: index for index, name in enumerate(classes)}
    val_actual = np.asarray([label_index[name] for name in target[val_rows]],
                            dtype=np.int64)
    val_result = metrics(val_actual, val_pred, classes)
    for key, saved_key in (("accuracy", "validation_accuracy"),
                           ("macro_f1", "validation_macro_f1")):
        if abs(val_result[key] - attention_manifest[saved_key]) > 1e-6:
            raise ValueError(f"Attention checkpoint does not reproduce validation {key}")
    print("Saved attention checkpoint reproduces validation metrics: "
          f"accuracy {val_result['accuracy']:.3f}; "
          f"macro F1 {val_result['macro_f1']:.3f}", flush=True)

    test_engineered = build_engineered_features(raw[test_rows], ids[test_rows],
                                                dates, feature_names, height, soil)
    auxiliary_test = transform_engineered(test_engineered, engineered_state)
    sequence_test = transform_temporal(raw[test_rows], temporal_state)
    if auxiliary_test.shape[1] != attention_manifest["auxiliary_count"]:
        raise ValueError("Test auxiliary width differs from saved attention model")
    attention_pred = predict(model, sequence_test, auxiliary_test, args.batch_size)
    observed_windows = sequence_test[:, -2, :].sum(dim=1).numpy().astype(np.int64)
    del raw, height, soil, val_engineered, test_engineered

    # Test targets enter only after the attention predictions are fixed.
    prior = pd.read_csv(prior_predictions_path, dtype={"id": "int64"})
    required_columns = {"id", "target", "s2_only_prediction", "combined_prediction",
                        "subregion", "observed_windows"}
    if not required_columns.issubset(prior.columns):
        raise ValueError("Earlier paired predictions lack required columns")
    if not np.array_equal(prior["id"].to_numpy(), ids[test_rows]):
        raise ValueError("Earlier CNN predictions use different test IDs or order")
    if not np.array_equal(prior["target"].to_numpy(), target[test_rows]):
        raise ValueError("Earlier CNN predictions use different test labels")
    if not np.array_equal(prior["subregion"].to_numpy(), subregion[test_rows]):
        raise ValueError("Earlier CNN predictions use different subregions")
    if not np.array_equal(prior["observed_windows"].to_numpy(), observed_windows):
        raise ValueError("Earlier CNN predictions use different observed-window counts")
    earlier_report = json.loads(prior_metrics_path.read_text(encoding="utf-8"))
    if earlier_report["classes"] != classes or earlier_report["cohort"]["test"] != len(test_rows):
        raise ValueError("Earlier paired report uses a different class or test cohort")
    try:
        actual = np.asarray([label_index[name] for name in target[test_rows]],
                            dtype=np.int64)
        s2_pred = np.asarray([label_index[name] for name in prior["s2_only_prediction"]],
                             dtype=np.int64)
        cnn_pred = np.asarray([label_index[name] for name in prior["combined_prediction"]],
                              dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"Unknown class in earlier predictions: {error}") from error
    s2_result = metrics(actual, s2_pred, classes)
    cnn_result = metrics(actual, cnn_pred, classes)
    for name, result in (("s2_only", s2_result), ("combined", cnn_result)):
        for key in ("accuracy", "macro_f1"):
            if abs(result[key] - earlier_report["test"][name][key]) > 1e-8:
                raise ValueError(f"Earlier {name} predictions disagree with saved {key}")
    attention_result = metrics(actual, attention_pred, classes)

    print("\nSame-cohort test comparison:")
    print("Model                      Accuracy  Macro F1")
    print(f"Sentinel-2 only            {s2_result['accuracy']:.3f}     "
          f"{s2_result['macro_f1']:.3f}")
    print(f"Sentinel-2 + CNN           {cnn_result['accuracy']:.3f}     "
          f"{cnn_result['macro_f1']:.3f}")
    print(f"Sentinel-2 + attention     {attention_result['accuracy']:.3f}     "
          f"{attention_result['macro_f1']:.3f}")
    print(f"Attention minus CNN: accuracy "
          f"{attention_result['accuracy'] - cnn_result['accuracy']:+.3f}; "
          f"macro F1 {attention_result['macro_f1'] - cnn_result['macro_f1']:+.3f}")
    print_metrics("Attention test", attention_result, classes)

    cnn_correct = cnn_pred == actual
    attention_correct = attention_pred == actual
    paired = {
        "both_correct": int((cnn_correct & attention_correct).sum()),
        "attention_only_correct": int((~cnn_correct & attention_correct).sum()),
        "cnn_only_correct": int((cnn_correct & ~attention_correct).sum()),
        "both_wrong": int((~cnn_correct & ~attention_correct).sum()),
    }
    print("\nPaired CNN versus attention correctness:")
    for key, count in paired.items():
        print(f"{key}: {count:,}")
    window_group = np.where(observed_windows < 10, "1-9",
                            np.where(observed_windows < 20, "10-19",
                                     np.where(observed_windows < 30, "20-29", "30-36")))
    by_subregion = group_results(subregion[test_rows], actual, cnn_pred, attention_pred)
    by_windows = group_results(window_group, actual, cnn_pred, attention_pred)
    print("\nTest accuracy by subregion (CNN, attention):")
    for row in by_subregion:
        print(f"{row['group']}: {row['stands']:,} stands; "
              f"{row['cnn_accuracy']:.3f}, {row['attention_accuracy']:.3f}")
    print("Test accuracy by observed windows (CNN, attention):")
    for row in by_windows:
        print(f"{row['group']}: {row['stands']:,} stands; "
              f"{row['cnn_accuracy']:.3f}, {row['attention_accuracy']:.3f}")

    report = {
        "cohort": {"train": len(train_rows), "validation": len(val_rows),
                   "test": len(test_rows)},
        "classes": classes,
        "attention_validation": {"accuracy": val_result["accuracy"],
                                 "macro_f1": val_result["macro_f1"]},
        "test": {"s2_only": s2_result, "cnn": cnn_result,
                 "attention": attention_result,
                 "attention_minus_cnn_accuracy": (attention_result["accuracy"]
                                                  - cnn_result["accuracy"]),
                 "attention_minus_cnn_macro_f1": (attention_result["macro_f1"]
                                                  - cnn_result["macro_f1"])},
        "cnn_vs_attention_correctness": paired,
        "test_by_subregion": by_subregion,
        "test_by_observed_windows": by_windows,
    }
    predictions = prior.copy()
    predictions["attention_prediction"] = np.asarray(classes)[attention_pred]
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temp:
        staged = Path(temp) / "attention_test"
        staged.mkdir()
        (staged / "metrics.json").write_text(json.dumps(report, indent=2) + "\n",
                                              encoding="utf-8")
        predictions.to_csv(staged / "predictions.csv", index=False)
        if args.output_dir.exists():
            raise FileExistsError(f"Evaluation output already exists: {args.output_dir}")
        staged.replace(args.output_dir)
    print(f"\nSaved attention test report: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
