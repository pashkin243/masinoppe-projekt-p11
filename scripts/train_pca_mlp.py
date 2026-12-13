"""Train a small neural classifier on the existing Sentinel-2 PCA dataset.

It trains only on the supplied train split and reports validation scores.
With --evaluate-test, it also scores the held-out test split once after training.
The fitted model stays in memory; no output files are written.

From the repository root:
    python scripts/train_pca_mlp.py

Repeat the small rehearsal:
    python scripts/train_pca_mlp.py --train-limit 5000 --val-limit 1000 --epochs 5

Compare a run that gives rare classes more influence:
    python scripts/train_pca_mlp.py --class-balance

After fixing the model settings, score the held-out test split:
    python scripts/train_pca_mlp.py --evaluate-test
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neural_network import MLPClassifier


DEFAULT_DATA = (
    Path(__file__).resolve().parents[1]
    / "data/processed/sentinel2_10day_stand_species_pca.npz"
)


def selected_rows(split: np.ndarray, name: str, limit: int | None,
                  rng: np.random.Generator) -> np.ndarray:
    rows = np.flatnonzero(split == name)
    if not len(rows):
        raise ValueError(f"Dataset has no {name} rows")
    if limit is not None and limit < len(rows):
        rows = rng.choice(rows, size=limit, replace=False)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="PCA NPZ input (default: repository's 44,083-stand dataset)")
    parser.add_argument("--train-limit", type=int, help="Use a random sample of N training stands")
    parser.add_argument("--val-limit", type=int, help="Use a random sample of N validation stands")
    parser.add_argument("--epochs", type=int, default=30, help="Maximum passes through training data")
    parser.add_argument("--hidden", type=int, default=64, help="Neurons in the single hidden layer")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-balance", action="store_true",
                        help="Give rare training classes more weight (square-root inverse frequency)")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Score the held-out test split after training")
    args = parser.parse_args()
    for name in ("train_limit", "val_limit", "epochs", "hidden", "batch_size"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not args.data.is_file():
        parser.error(f"PCA dataset not found: {args.data}")
    if args.evaluate_test and (args.train_limit is not None or args.val_limit is not None):
        parser.error("--evaluate-test requires full train and validation splits")

    with np.load(args.data, allow_pickle=False) as data:
        required = {"X", "target", "split", "class_names"}
        if not required.issubset(data.files):
            parser.error(f"PCA dataset lacks: {sorted(required - set(data.files))}")
        X = data["X"]
        y = data["target"]
        split = data["split"]
        classes = data["class_names"]
    if X.ndim != 2 or len(X) != len(y) or len(y) != len(split):
        parser.error("Expected one PCA feature row, target and split per stand")
    if not np.isfinite(X).all():
        parser.error("PCA features contain missing or infinite values")

    rng = np.random.default_rng(args.seed)
    train = selected_rows(split, "train", args.train_limit, rng)
    val = selected_rows(split, "val", args.val_limit, rng)
    labels, inverse, counts = np.unique(y[train], return_inverse=True,
                                        return_counts=True)
    sample_weight = None
    if args.class_balance:
        class_weight = np.sqrt(len(train) / (len(labels) * counts))
        # Keep the average training weight at one, so the loss scale stays similar.
        class_weight /= np.average(class_weight, weights=counts)
        sample_weight = class_weight[inverse]
    model = MLPClassifier(
        hidden_layer_sizes=(args.hidden,),
        batch_size=args.batch_size,
        max_iter=args.epochs,
        random_state=args.seed,
        verbose=True,
    )
    print(f"Dataset: {X.shape[0]:,} stands, {X.shape[1]} PCA features")
    print(f"Training on {len(train):,}; validating on {len(val):,}; "
          f"at most {args.epochs} epochs", flush=True)
    if args.class_balance:
        print("Class weighting: square-root inverse frequency")
        print("Training counts and weights: " + ", ".join(
            f"{label}={count} (x{weight:.2f})"
            for label, count, weight in zip(labels, counts, class_weight)
        ), flush=True)
    start = time.perf_counter()
    with warnings.catch_warnings():
        # Reaching the deliberate epoch cap is normal for this short experiment.
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X[train], y[train], sample_weight=sample_weight)
    elapsed = time.perf_counter() - start
    predicted = model.predict(X[val])

    majority = labels[np.argmax(counts)]
    baseline = float(np.mean(y[val] == majority))
    accuracy = accuracy_score(y[val], predicted)
    macro_f1 = f1_score(y[val], predicted, labels=classes,
                        average="macro", zero_division=0)
    print(f"\nTraining time: {elapsed:.1f} seconds")
    print(f"Epochs completed: {model.n_iter_}; final training loss: {model.loss_:.4f}")
    print(f"Majority-class validation accuracy ({majority}): {baseline:.3f}")
    print(f"Validation accuracy: {accuracy:.3f}")
    print(f"Validation macro F1: {macro_f1:.3f}")
    print(classification_report(y[val], predicted, labels=classes,
                                zero_division=0))
    if args.evaluate_test:
        test = selected_rows(split, "test", None, rng)
        test_predicted = model.predict(X[test])
        test_macro_f1 = f1_score(y[test], test_predicted, labels=classes,
                                 average="macro", zero_division=0)
        print(f"\nHeld-out test stands: {len(test):,}")
        print(f"Test accuracy: {accuracy_score(y[test], test_predicted):.3f}")
        print(f"Test macro F1: {test_macro_f1:.3f}")
        print(classification_report(y[test], test_predicted, labels=classes,
                                    zero_division=0))


if __name__ == "__main__":
    main()
