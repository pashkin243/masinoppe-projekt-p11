"""Train XGBoost with Sentinel-2 and soil features."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.pca_analysis import fit_pca
from src.paths import PATHS, REPO_ROOT

params = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "tree_method": "hist",
    "max_bin": 32,
    "n_jobs": 6,
    "random_state": 42,
}


def load_soil_features(ids, train):
    # Load soil features
    soil = pd.read_csv(
        PATHS.intermediate / "stand_soil_features.csv",
        dtype={"id": str}
    ).set_index("id").reindex(ids.astype(str))

    numeric = ["sand1", "silt1", "clay1", "soc1", "soil_coverage_pct"]
    category = ["dominant_soil_type"]

    soil[category] = soil[category].fillna("__missing__")

    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore",
                              sparse_output=False), category),
    ])

    preprocessor.fit(soil.loc[train])
    X_soil = preprocessor.transform(soil).astype(np.float32)
    return X_soil


def reduce_features(X_combined, data, pca_output):
    # Fit PCA on the combined training features.
    pca_pipeline = fit_pca(X_combined, data["split"])
    X_pca = pca_pipeline.transform(X_combined)
    pca = pca_pipeline.named_steps["pca"]
    print(f"PCA retained {pca.n_components_} components "
          f"({pca.explained_variance_ratio_.sum():.2%} of training variance).")
    np.savez_compressed(pca_output, X=X_pca, **{key: data[key] for key in data.files if key != "X"})
    return X_pca


def score_model(name, X, data):
    train = data["split"] == "train"
    val = data["split"] == "val"
    # Classification
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(data["target"][train])

    clf = XGBClassifier(**params)
    clf.fit(
        X[train], y_train,
        sample_weight=compute_sample_weight("balanced", y_train)
    )

    # Validation
    pred = encoder.inverse_transform(clf.predict(X[val]))

    return {
        "variant": name,
        "split": "val",
        "accuracy": accuracy_score(data["target"][val], pred),
        "macro_f1": f1_score(
            data["target"][val], pred,
            labels=encoder.classes_, average="macro", zero_division=0
        ),
    }


def main():
    with np.load(PATHS.intermediate / "sentinel2_10day_stand_species.npz") as data:
        X_raw = data["X"].reshape(len(data["id"]), -1).astype(np.float32)
        X_soil = load_soil_features(data["id"], data["split"] == "train")
        X_combined = np.column_stack([X_raw, X_soil])
        X_pca = reduce_features(
            X_combined, data, PATHS.processed / "sentinel2_10day_stand_species_soil_pca.npz"
        )
        results = pd.DataFrame([
            score_model("sentinel2_soil", X_combined, data),
            score_model("sentinel2_soil_pca", X_pca, data),
        ])
    print(results.to_string(index=False))
    results.to_csv(REPO_ROOT / "analysis" / "soil_benchmark_with_soil.csv", index=False)


if __name__ == "__main__":
    main()
