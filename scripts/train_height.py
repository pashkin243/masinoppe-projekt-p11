"""Train Sentinel-2 classifiers with elevation, optional soil, and joint PCA."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_soil import load_soil_features, reduce_features, score_model
from src.paths import PATHS, REPO_ROOT


def main():
    with np.load(PATHS.intermediate / "sentinel2_10day_stand_species.npz") as data:
        ids = data["id"]
        X_raw = data["X"].reshape(len(ids), -1).astype(np.float32)
        X_height = pd.read_csv(
            PATHS.intermediate / "stand_height_features.csv", dtype={"id": str}, index_col="id"
        ).loc[ids].to_numpy(dtype=np.float32)
        X_soil = load_soil_features(ids, data["split"] == "train")

        results = []
        for variant, inputs in [
            ("height", (X_raw, X_height)),
            ("height_soil", (X_raw, X_height, X_soil)),
        ]:
            name = f"sentinel2_{variant}"
            X = np.column_stack(inputs)
            results.append(score_model(name, X, data))
            pca_output = PATHS.processed / f"sentinel2_10day_stand_species_{variant}_pca.npz"
            X_pca = reduce_features(X, data, pca_output)
            results.append(score_model(f"{name}_pca", X_pca, data))
            del X, X_pca

    results = pd.DataFrame(results)
    print(results.to_string(index=False))
    results.to_csv(REPO_ROOT / "analysis" / "height_benchmark.csv", index=False)


if __name__ == "__main__":
    main()
