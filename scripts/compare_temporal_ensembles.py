"""Compare fixed probability averages of frozen 2025 temporal models.

This reads the saved CNN, Transformer and GRU checkpoints, verifies that each
reproduces its recorded validation score, and compares three predeclared
soft-voting combinations on the same 5,423 validation stands. No model is
trained and no test stand is scored.

From the repository root:
    python -u scripts/compare_temporal_ensembles.py \
        --output-dir outputs/ensemble_validation_seed42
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

from compare_temporal_cnn_engineered import (
    DEFAULT_DATA,
    DEFAULT_HEIGHT,
    DEFAULT_SOIL,
    ROOT,
    FusionCNN,
    build_engineered_features,
    transform_engineered,
    transform_temporal,
)
from evaluate_temporal_cnn_engineered_test import metrics
from predict_temporal_cnn_engineered import load_bundle
from prepare_metsaregister_2022_features import read_aux_table
from train_temporal_attention_engineered import TemporalAttentionFusion
from train_temporal_gru_engineered import TemporalGRUFusion


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_manifest(folder: Path, expected_model: str, script_name: str,
                     script_hash_key: str, cnn: dict, cnn_folder: Path) -> dict:
    manifest_path = folder / "manifest.json"
    scaling_path = folder / "preprocessing.npz"
    weights_path = folder / "model.pt"
    for path in (manifest_path, scaling_path, weights_path):
        if not path.is_file():
            raise FileNotFoundError(f"Model bundle is missing {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1 or manifest.get("model") != expected_model:
        raise ValueError(f"Unsupported model bundle: {folder}")
    if manifest.get("source_sha256") != cnn["source_sha256"]:
        raise ValueError(f"{expected_model} feature-building source differs from CNN")
    script_path = Path(__file__).resolve().with_name(script_name)
    if manifest.get(script_hash_key) != sha256(script_path):
        raise ValueError(f"{expected_model} code differs from its saved checkpoint")
    if sha256(scaling_path) != sha256(cnn_folder / "preprocessing.npz"):
        raise ValueError(f"{expected_model} preprocessing differs from CNN")
    for key in ("classes", "window_start", "feature_names", "numeric_columns",
                "soil_columns", "auxiliary_count", "train_stands", "validation_stands"):
        if manifest.get(key) != cnn.get(key):
            raise ValueError(f"{expected_model} and CNN disagree on {key}")
    return manifest


def probabilities(model: torch.nn.Module, sequence: torch.Tensor,
                  auxiliary: torch.Tensor, batch_size: int) -> np.ndarray:
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(sequence), batch_size):
            end = start + batch_size
            logits = model(sequence[start:end], auxiliary[start:end])
            parts.append(torch.softmax(logits, dim=1).numpy())
    return np.concatenate(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cnn-model-dir", type=Path,
                        default=ROOT / "outputs/combined_cnn_seed42")
    parser.add_argument("--attention-model-dir", type=Path,
                        default=ROOT / "outputs/temporal_attention_seed42")
    parser.add_argument("--gru-model-dir", type=Path,
                        default=ROOT / "outputs/temporal_gru_seed42")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--height", type=Path, default=DEFAULT_HEIGHT)
    parser.add_argument("--soil", type=Path, default=DEFAULT_SOIL)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    for path in (args.data, args.height, args.soil):
        if not path.is_file():
            parser.error(f"Input file not found: {path}")

    cnn, temporal_state, engineered_state = load_bundle(args.cnn_model_dir)
    attention = checked_manifest(
        args.attention_model_dir, "TemporalAttentionFusion",
        "train_temporal_attention_engineered.py", "attention_script_sha256",
        cnn, args.cnn_model_dir,
    )
    gru = checked_manifest(
        args.gru_model_dir, "TemporalGRUFusion",
        "train_temporal_gru_engineered.py", "gru_script_sha256",
        cnn, args.cnn_model_dir,
    )
    classes = cnn["classes"]
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    with np.load(args.data, allow_pickle=False) as data:
        required = {"X", "id", "split", "target", "window_start",
                    "feature_names", "class_names"}
        if not required.issubset(data.files):
            parser.error(f"Dataset lacks: {sorted(required - set(data.files))}")
        raw = data["X"]
        ids = data["id"].astype(np.int64)
        split = data["split"]
        target = data["target"]
        dates = data["window_start"]
        feature_names = data["feature_names"]
        dataset_classes = data["class_names"]
    if raw.ndim != 3 or any(len(value) != len(raw)
                            for value in (ids, split, target)):
        parser.error("Expected one time series, ID, split and target per stand")
    if len(np.unique(ids)) != len(ids):
        parser.error("Dataset contains duplicate stand IDs")
    if raw.shape[1:] != (len(dates), len(feature_names)):
        parser.error("Time-series dimensions do not match dates and features")
    if ([str(value) for value in dates] != cnn["window_start"] or
            [str(value) for value in feature_names] != cnn["feature_names"] or
            [str(value) for value in dataset_classes] != classes):
        parser.error("Dataset schema differs from the frozen models")

    height = read_aux_table(args.height)
    soil = read_aux_table(args.soil)
    shared = np.isin(ids, height.index.to_numpy()) & np.isin(ids, soil.index.to_numpy())
    train_rows = np.flatnonzero(shared & (split == "train"))
    val_rows = np.flatnonzero(shared & (split == "val"))
    test_count = int((shared & (split == "test")).sum())
    if (len(train_rows) != cnn["train_stands"] or
            len(val_rows) != cnn["validation_stands"] or not len(val_rows)):
        parser.error("Training or validation cohort differs from saved models")
    if int(shared.sum()) != len(train_rows) + len(val_rows) + test_count:
        parser.error("Shared cohort contains an unrecognized split")
    print(f"Validation stands: {len(val_rows):,}; "
          f"test stands excluded: {test_count:,}", flush=True)
    label_index = {name: index for index, name in enumerate(classes)}
    try:
        actual = np.asarray([label_index[name] for name in target[val_rows]],
                            dtype=np.int64)
    except KeyError as error:
        parser.error(f"Validation target absent from model classes: {error}")

    engineered = build_engineered_features(raw[val_rows], ids[val_rows],
                                            dates, feature_names, height, soil)
    auxiliary = transform_engineered(engineered, engineered_state)
    sequence = transform_temporal(raw[val_rows], temporal_state)
    if auxiliary.shape[1] != cnn["auxiliary_count"]:
        raise ValueError("Engineered feature width differs from saved models")
    del raw, engineered, height, soil

    cnn_model = FusionCNN(len(feature_names), len(classes), cnn["channels"],
                          cnn["auxiliary_count"])
    cnn_model.load_state_dict(torch.load(args.cnn_model_dir / "model.pt",
                                         map_location="cpu", weights_only=True))
    attention_arch = attention["architecture"]
    attention_model = TemporalAttentionFusion(
        feature_count=len(feature_names), auxiliary_count=cnn["auxiliary_count"],
        class_count=len(classes), window_count=len(dates),
        width=attention_arch["width"], heads=attention_arch["heads"],
        layers=attention_arch["layers"],
    )
    attention_model.load_state_dict(torch.load(args.attention_model_dir / "model.pt",
                                               map_location="cpu", weights_only=True))
    gru_model = TemporalGRUFusion(
        feature_count=len(feature_names), auxiliary_count=cnn["auxiliary_count"],
        class_count=len(classes), window_count=len(dates),
        hidden=gru["architecture"]["hidden"],
    )
    gru_model.load_state_dict(torch.load(args.gru_model_dir / "model.pt",
                                         map_location="cpu", weights_only=True))

    base_probs = {
        "cnn": probabilities(cnn_model, sequence, auxiliary, args.batch_size),
        "transformer": probabilities(attention_model, sequence, auxiliary,
                                     args.batch_size),
        "gru": probabilities(gru_model, sequence, auxiliary, args.batch_size),
    }
    for name, manifest in (("cnn", cnn), ("transformer", attention), ("gru", gru)):
        result = metrics(actual, base_probs[name].argmax(axis=1), classes)
        for key, saved_key in (("accuracy", "validation_accuracy"),
                               ("macro_f1", "validation_macro_f1")):
            if abs(result[key] - manifest[saved_key]) > 1e-6:
                raise ValueError(f"Frozen {name} does not reproduce validation {key}")
    print("All three saved models reproduce their validation scores.", flush=True)

    # These three blends are fixed before consulting any ensemble test labels.
    blends = {
        "transformer_cnn_equal": (base_probs["transformer"] + base_probs["cnn"]) / 2,
        "transformer_gru_equal": (base_probs["transformer"] + base_probs["gru"]) / 2,
        "three_model_equal": (base_probs["transformer"] + base_probs["cnn"]
                              + base_probs["gru"]) / 3,
    }
    all_probs = {**base_probs, **blends}
    results = {name: metrics(actual, values.argmax(axis=1), classes)
               for name, values in all_probs.items()}
    print("\nSame-cohort validation comparison:")
    print("Model                      Accuracy  Macro F1  Difference vs Transformer")
    reference_f1 = results["transformer"]["macro_f1"]
    for name, result in results.items():
        print(f"{name:<27}{result['accuracy']:.3f}     {result['macro_f1']:.3f}"
              f"     {result['macro_f1'] - reference_f1:+.3f}")
    selected = max(results, key=lambda name: results[name]["macro_f1"])
    print(f"Best validation macro F1: {selected} "
          f"({results[selected]['macro_f1']:.3f})", flush=True)
    for name in base_probs:
        mean_confidence = float(base_probs[name].max(axis=1).mean())
        print(f"Mean top-class probability, {name}: {mean_confidence:.3f}")

    report = {
        "cohort": {"train": len(train_rows), "validation": len(val_rows),
                   "test_not_scored": test_count},
        "classes": classes,
        "weights": {
            "cnn": {"cnn": 1.0},
            "transformer": {"transformer": 1.0},
            "gru": {"gru": 1.0},
            "transformer_cnn_equal": {"transformer": 0.5, "cnn": 0.5},
            "transformer_gru_equal": {"transformer": 0.5, "gru": 0.5},
            "three_model_equal": {"transformer": 1 / 3, "cnn": 1 / 3,
                                  "gru": 1 / 3},
        },
        "best_validation_model": selected,
        "validation": results,
        "mean_top_class_probability": {
            name: float(values.max(axis=1).mean())
            for name, values in base_probs.items()
        },
    }
    predictions = pd.DataFrame({"id": ids[val_rows], "target": target[val_rows]})
    for name, values in all_probs.items():
        predictions[f"{name}_prediction"] = np.asarray(classes)[values.argmax(axis=1)]
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temp:
        staged = Path(temp) / "ensemble_validation"
        staged.mkdir()
        (staged / "metrics.json").write_text(json.dumps(report, indent=2) + "\n",
                                              encoding="utf-8")
        predictions.to_csv(staged / "predictions.csv", index=False)
        np.savez_compressed(staged / "probabilities.npz", ids=ids[val_rows],
                            classes=np.asarray(classes), **all_probs)
        if args.output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {args.output_dir}")
        staged.replace(args.output_dir)
    print(f"Saved ensemble validation report: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
