"""Create optional PCA features using preprocessing fitted only on training stands."""

import pickle
from operator import methodcaller
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

INPUT = Path("data/intermediate/sentinel2_10day_stand_species.npz")
OUTPUT = Path("data/processed/sentinel2_10day_stand_species_pca.npz")
VARIANCE = 0.95


def fit_pca(X, splits):
    """Fit PCA preprocessing on train rows of a feature matrix or time series."""
    if not 0 < VARIANCE < 1:
        raise ValueError("VARIANCE must be strictly between 0 and 1.")
    if X.ndim not in (2, 3) or X.shape[0] == 0 or splits.shape != (len(X),):
        raise ValueError("Expected a nonempty feature matrix or time series and one split per stand.")

    if not np.isin(splits, ["train", "val", "test"]).all():
        raise ValueError("Splits must be train, val or test.")
    train = splits == "train"
    if train.sum() < 2:
        raise ValueError("PCA requires at least two training stands.")
    if np.isinf(X).any():
        raise ValueError("X must contain finite observations or NaN, not infinity.")
    flat = X.reshape(len(X), -1)
    usable = ~np.isnan(flat[train]).all(axis=0)
    if not usable.any():
        raise ValueError("All feature columns are missing in training data.")

    pipeline = Pipeline([
        ("flatten", FunctionTransformer(methodcaller("reshape", -1, flat.shape[1]))),
        ("columns", ColumnTransformer([("usable", "passthrough", np.flatnonzero(usable))])),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=VARIANCE, svd_solver="full")),
    ])

    print("Fitting PCA on training data...", flush=True)
    pipeline.fit(X[train])
    pca = pipeline.named_steps["pca"]
    if not np.isfinite(pca.explained_variance_ratio_).all():
        raise ValueError("Training data has no usable variance for PCA.")
    return pipeline


def main():
    if OUTPUT.suffix != ".npz" or OUTPUT.resolve() == INPUT.resolve():
        raise ValueError("OUTPUT must be a separate .npz file, not the input dataset.")
    pipeline_path = OUTPUT.with_suffix(".pkl")

    with np.load(INPUT, allow_pickle=False) as source:
        data = {key: source[key] for key in source.files}
    X = data["X"]
    splits = data["split"]
    pipeline = fit_pca(X, splits)
    pca = pipeline.named_steps["pca"]
    data["X"] = pipeline.transform(X)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **data)
    with pipeline_path.open("wb") as handle:
        pickle.dump(pipeline, handle)

    print("PCA components:", pca.n_components_)
    print(f"Explained variance retained: {pca.explained_variance_ratio_.sum():.4%}")

    flat = X.reshape(len(X), -1)
    usable = pipeline.named_steps["columns"].transformers_[0][2]
    missing = int(np.isnan(flat).sum())
    remaining_missing = int(np.isnan(flat[:, usable]).sum())
    print(f"Stands: {len(X):,}")
    print(f"Original flattened features: {flat.shape[1]:,}")
    print(f"Completely missing training columns removed: {flat.shape[1] - len(usable):,}")
    print(f"Missing values before imputation (original): {missing:,} / {flat.size:,} ({missing / flat.size:.2%})")
    print(f"Missing values before imputation (retained columns): {remaining_missing:,} ({remaining_missing / (len(X) * len(usable)):.2%})")
    print(f"Features after column removal, imputation and scaling: {len(usable):,}")

    print("Split counts:", {name: int((splits == name).sum()) for name in ("train", "val", "test")})
    print(f"Output: {OUTPUT.resolve()}")
    print(f"Fitted pipeline: {pipeline_path.resolve()}")


if __name__ == "__main__":
    main()
