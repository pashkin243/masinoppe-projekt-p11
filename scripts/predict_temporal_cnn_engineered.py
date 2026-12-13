"""Predict stand species with a saved combined Sentinel-2 and engineered CNN.

Run from the repository root after exporting a model bundle:
    python scripts/predict_temporal_cnn_engineered.py \
        --model-dir outputs/combined_cnn_seed42 \
        --output outputs/combined_cnn_predictions.csv

The input NPZ must contain X, id, window_start, and feature_names in the
same schema as the training NPZ. Labels and split names are never read.
Only stands present in both auxiliary tables receive predictions.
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

from compare_temporal_cnn_engineered import (
    DEFAULT_DATA,
    DEFAULT_HEIGHT,
    DEFAULT_SOIL,
    FusionCNN,
    build_engineered_features,
    source_hashes,
    transform_engineered,
    transform_temporal,
)
from prepare_metsaregister_2022_features import read_aux_table


def load_bundle(folder: Path) -> tuple[dict, dict, dict]:
    paths = [folder / name for name in ("manifest.json", "preprocessing.npz", "model.pt")]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Model bundle is missing {path}")
    manifest = json.loads(paths[0].read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1 or manifest.get("model") != "FusionCNN":
        raise ValueError("Unsupported model bundle format")
    if manifest.get("source_sha256") != source_hashes():
        raise ValueError("Feature-building or model code differs from the exported version")
    with np.load(paths[1], allow_pickle=False) as saved:
        keys = {
            "temporal_lower", "temporal_median", "temporal_upper", "temporal_spread",
            "engineered_lower", "engineered_median", "engineered_upper",
            "engineered_spread",
        }
        if not keys.issubset(saved.files):
            raise ValueError(f"Missing preprocessing arrays: {sorted(keys - set(saved.files))}")
        values = {key: saved[key] for key in keys}
    temporal = {key: values[f"temporal_{key}"]
                for key in ("lower", "median", "upper", "spread")}
    engineered = {key: values[f"engineered_{key}"]
                  for key in ("lower", "median", "upper", "spread")}
    engineered["numeric_columns"] = manifest["numeric_columns"]
    engineered["soil_columns"] = manifest["soil_columns"]
    return manifest, temporal, engineered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--height", type=Path, default=DEFAULT_HEIGHT)
    parser.add_argument("--soil", type=Path, default=DEFAULT_SOIL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists():
        parser.error(f"Prediction output already exists: {args.output}")
    for path in (args.data, args.height, args.soil):
        if not path.is_file():
            parser.error(f"Input file not found: {path}")
    if args.output.resolve() in {args.data.resolve(), args.height.resolve(),
                                 args.soil.resolve()}:
        parser.error("--output must differ from the input files")

    manifest, temporal_state, engineered_state = load_bundle(args.model_dir)
    classes = manifest["classes"]
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("Invalid class order in model manifest")
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    with np.load(args.data, allow_pickle=False) as data:
        required = {"X", "id", "window_start", "feature_names"}
        if not required.issubset(data.files):
            parser.error(f"Dataset lacks: {sorted(required - set(data.files))}")
        raw = data["X"]
        ids = data["id"].astype(np.int64)
        dates = data["window_start"]
        feature_names = data["feature_names"]
    if raw.ndim != 3 or len(raw) != len(ids):
        parser.error("Expected one time series and ID per stand")
    if len(np.unique(ids)) != len(ids):
        parser.error("Dataset contains duplicate stand IDs")
    if raw.shape[1:] != (len(dates), len(feature_names)):
        parser.error("Time-series dimensions do not match dates and features")
    if ([str(value) for value in dates] != manifest["window_start"] or
            [str(value) for value in feature_names] != manifest["feature_names"]):
        parser.error("Dataset window dates or feature order differs from the saved model")
    if temporal_state["median"].shape != (raw.shape[2],):
        raise ValueError("Saved temporal scaling does not match the feature count")
    if engineered_state["median"].shape != (len(engineered_state["numeric_columns"]),):
        raise ValueError("Saved engineered scaling does not match the numeric feature count")

    height = read_aux_table(args.height)
    soil = read_aux_table(args.soil)
    shared = np.isin(ids, height.index.to_numpy()) & np.isin(ids, soil.index.to_numpy())
    print(f"Input stands: {len(ids):,}; auxiliary overlap: {int(shared.sum()):,}; "
          f"skipped: {int((~shared).sum()):,}", flush=True)
    if not shared.any():
        raise ValueError("No input stands are present in both auxiliary tables")
    selected_raw = raw[shared]
    selected_ids = ids[shared]
    del raw
    engineered = build_engineered_features(selected_raw, selected_ids, dates,
                                           feature_names, height, soil)
    auxiliary = transform_engineered(engineered, engineered_state)
    sequence = transform_temporal(selected_raw, temporal_state)
    del selected_raw, engineered, height, soil
    if auxiliary.shape[1] != manifest["auxiliary_count"]:
        raise ValueError("Saved engineered feature count differs from the model")

    model = FusionCNN(len(feature_names), len(classes), manifest["channels"],
                      manifest["auxiliary_count"])
    model.load_state_dict(torch.load(args.model_dir / "model.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(sequence), args.batch_size):
            end = start + args.batch_size
            scores = model(sequence[start:end], auxiliary[start:end])
            probabilities.append(torch.softmax(scores, dim=1).numpy())
    proba = np.concatenate(probabilities)
    choice = proba.argmax(axis=1)
    output = pd.DataFrame({
        "id": selected_ids,
        "predicted_species": np.asarray(classes)[choice],
        "confidence": proba[np.arange(len(proba)), choice],
    })
    for index, name in enumerate(classes):
        output[f"prob_{name}"] = proba[:, index]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / args.output.name
        output.to_csv(staged, index=False)
        if args.output.exists():
            raise FileExistsError(f"Prediction output already exists: {args.output}")
        staged.replace(args.output)
    print(f"Saved {len(output):,} predictions to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
