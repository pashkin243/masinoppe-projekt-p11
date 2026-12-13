"""Train a small temporal CNN on the existing 36-window Sentinel-2 dataset.

Run from the repository root with the project's Python environment:
    python scripts/train_temporal_cnn.py

Inspect validation errors, then try the longer-range model:
    python scripts/train_temporal_cnn.py --validation-report
    python scripts/train_temporal_cnn.py --architecture dilated --validation-report

Give LM errors slightly more weight in the original model:
    python scripts/train_temporal_cnn.py --lm-weight 1.5 --validation-report

Uses only train rows to fit feature scaling and model weights. Validation rows
select the best epoch. With --evaluate-test, the selected model scores the
held-out test split once. No model or output files are saved. Requires PyTorch,
NumPy and scikit-learn.

After fixing the model settings, score the held-out test split:
    python scripts/train_temporal_cnn.py --evaluate-test
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn


DEFAULT_DATA = (
    Path(__file__).resolve().parents[1]
    / "data/intermediate/sentinel2_10day_stand_species.npz"
)


class TemporalCNN(nn.Module):
    """Learn seasonal patterns, then pool over observed windows."""

    def __init__(self, feature_count: int, class_count: int, channels: int,
                 architecture: str = "baseline") -> None:
        super().__init__()
        # Two extra channels indicate observed windows and their calendar position.
        if architecture == "baseline":
            self.features = nn.Sequential(
                nn.Conv1d(feature_count + 2, channels, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.Conv1d(channels, channels, kernel_size=5, padding=2),
                nn.ReLU(),
            )
            self.skip = None
        elif architecture == "dilated":
            # Dilations 1, 2 and 6 give a 37-window receptive field.
            self.features = nn.Sequential(
                nn.Conv1d(feature_count + 2, channels, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.Conv1d(channels, channels, kernel_size=5, padding=4, dilation=2),
                nn.ReLU(),
                nn.Conv1d(channels, channels, kernel_size=5, padding=12, dilation=6),
                nn.ReLU(),
            )
            self.skip = nn.Conv1d(feature_count + 2, channels, kernel_size=1)
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        self.classifier = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(channels, class_count),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        observed = sequence[:, -2:-1, :]
        hidden = self.features(sequence)
        if self.skip is not None:
            hidden = torch.relu(hidden + self.skip(sequence))
        mean = (hidden * observed).sum(dim=-1) / observed.sum(dim=-1).clamp(min=1)
        maximum = hidden.masked_fill(observed == 0, -1e4).amax(dim=-1)
        return self.classifier(torch.cat((mean, maximum), dim=1))


def selected_rows(split: np.ndarray, name: str, limit: int | None,
                  rng: np.random.Generator) -> np.ndarray:
    rows = np.flatnonzero(split == name)
    if not len(rows):
        raise ValueError(f"Dataset has no {name} rows")
    if limit is not None and limit < len(rows):
        rows = rng.choice(rows, size=limit, replace=False)
    return rows


def prepare_features(train_raw: np.ndarray, val_raw: np.ndarray,
                     test_raw: np.ndarray | None = None) -> tuple[torch.Tensor, ...]:
    """Clip and scale each feature using observed training values only."""
    inputs = [("training", train_raw), ("validation", val_raw)]
    if test_raw is not None:
        inputs.append(("test", test_raw))
    for name, raw in inputs:
        finite = np.isfinite(raw)
        observed = finite.any(axis=2)
        if not np.array_equal(observed, finite.all(axis=2)):
            raise ValueError(f"{name} contains a partially observed window")
        if not observed.any(axis=1).all():
            raise ValueError(f"{name} contains a stand with no observed windows")

    lower, p25, median, p75, upper = np.nanpercentile(
        train_raw, [1, 25, 50, 75, 99], axis=(0, 1)
    )
    if not np.isfinite(np.stack((lower, p25, median, p75, upper))).all():
        raise ValueError("A feature has no finite observations in the training split")
    spread = np.maximum(p75 - p25, 1e-6)

    def encode(raw: np.ndarray) -> torch.Tensor:
        observed = np.isfinite(raw).all(axis=2).astype(np.float32)
        scaled = (np.clip(raw, lower, upper) - median) / spread
        scaled = np.nan_to_num(scaled, nan=0.0).astype(np.float32)
        scaled = np.clip(scaled, -5, 5)
        calendar = np.broadcast_to(
            np.linspace(-1, 1, raw.shape[1], dtype=np.float32), observed.shape
        )
        channels = np.concatenate(
            (scaled, observed[..., None], calendar[..., None]), axis=2
        )
        return torch.from_numpy(np.ascontiguousarray(channels.transpose(0, 2, 1)))

    return tuple(encode(raw) for _, raw in inputs)


def evaluate(model: TemporalCNN, X: torch.Tensor, y: torch.Tensor,
             batch_size: int, criterion: nn.Module,
             class_count: int) -> tuple[float, float, float, np.ndarray]:
    model.eval()
    total_loss = 0.0
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            logits = model(X[start:start + batch_size])
            truth = y[start:start + batch_size]
            total_loss += criterion(logits, truth).item() * len(truth)
            predictions.append(logits.argmax(dim=1).numpy())
    predicted = np.concatenate(predictions)
    actual = y.numpy()
    return (
        total_loss / len(y),
        accuracy_score(actual, predicted),
        f1_score(actual, predicted, labels=np.arange(class_count),
                 average="macro", zero_division=0),
        predicted,
    )


def print_validation_diagnostics(actual: np.ndarray, predicted: np.ndarray,
                                 classes: np.ndarray, subregions: np.ndarray,
                                 observed_windows: np.ndarray) -> None:
    """Summarize validation errors without consulting the test split."""
    matrix = confusion_matrix(actual, predicted, labels=np.arange(len(classes)))
    print("\nValidation confusion matrix (rows=actual, columns=predicted):")
    print("species," + ",".join(classes))
    for name, row in zip(classes, matrix):
        print(f"{name}," + ",".join(str(int(count)) for count in row))

    print("\nValidation accuracy by number of observed windows:")
    for lower, upper in ((1, 9), (10, 19), (20, 29), (30, 36)):
        group = (observed_windows >= lower) & (observed_windows <= upper)
        if group.any():
            print(f"{lower:2d}-{upper:2d}: {group.sum():4d} stands, "
                  f"accuracy {accuracy_score(actual[group], predicted[group]):.3f}")

    print("\nValidation accuracy by subregion:")
    for name in np.unique(subregions):
        group = subregions == name
        print(f"{name}: {group.sum():4d} stands, "
              f"accuracy {accuracy_score(actual[group], predicted[group]):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--channels", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--architecture", choices=("baseline", "dilated"),
                        default="baseline", help="Temporal model to train")
    parser.add_argument("--validation-report", action="store_true",
                        help="Show validation confusion and coverage breakdowns")
    parser.add_argument("--lm-weight", type=float, default=1.0,
                        help="Training loss weight for LM (default: 1.0)")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Score the held-out test split after validation selects an epoch")
    args = parser.parse_args()
    for name in ("epochs", "patience", "channels", "batch_size", "train_limit", "val_limit"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not args.data.is_file():
        parser.error(f"Dataset not found: {args.data}")
    if not np.isfinite(args.lm_weight) or args.lm_weight < 1:
        parser.error("--lm-weight must be a finite number at least 1.0")
    if args.evaluate_test and (args.train_limit is not None or args.val_limit is not None):
        parser.error("--evaluate-test requires full train and validation splits")

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    with np.load(args.data, allow_pickle=False) as data:
        required = {"X", "target", "split", "class_names"}
        if not required.issubset(data.files):
            parser.error(f"Dataset lacks: {sorted(required - set(data.files))}")
        if args.validation_report and "subregion" not in data.files:
            parser.error("Validation breakdown requires subregion in the dataset")
        X = data["X"]
        target = data["target"]
        split = data["split"]
        classes = data["class_names"]
        subregion = data["subregion"] if args.validation_report else None
    if X.ndim != 3 or len(X) != len(target) or len(X) != len(split):
        parser.error("Expected one time series, target and split per stand")

    train = selected_rows(split, "train", args.train_limit, rng)
    val = selected_rows(split, "val", args.val_limit, rng)
    test = selected_rows(split, "test", None, rng) if args.evaluate_test else None
    index = {name: position for position, name in enumerate(classes)}
    if args.lm_weight != 1.0 and "LM" not in index:
        parser.error("--lm-weight requires an LM class in the dataset")
    try:
        y_train = torch.tensor([index[name] for name in target[train]], dtype=torch.long)
        y_val = torch.tensor([index[name] for name in target[val]], dtype=torch.long)
        y_test = (torch.tensor([index[name] for name in target[test]], dtype=torch.long)
                  if test is not None else None)
    except KeyError as error:
        parser.error(f"Target absent from class_names: {error}")

    print(f"Dataset: {len(X):,} stands, {X.shape[1]} windows, "
          f"{X.shape[2]} features", flush=True)
    print(f"Architecture: {args.architecture}", flush=True)
    if args.lm_weight != 1.0:
        print(f"LM training loss weight: x{args.lm_weight:g}", flush=True)
        print("Training loss is weighted; validation loss is unweighted", flush=True)
    print(f"Training on {len(train):,}; validating on {len(val):,}; "
          f"at most {args.epochs} epochs", flush=True)
    start = time.perf_counter()
    train_raw, val_raw = X[train], X[val]
    val_observed_windows = (np.isfinite(val_raw).all(axis=2).sum(axis=1)
                            if args.validation_report else None)
    test_raw = X[test] if test is not None else None
    del X
    prepared = prepare_features(train_raw, val_raw, test_raw)
    X_train, X_val = prepared[:2]
    X_test = prepared[2] if test is not None else None
    del train_raw, val_raw, test_raw, prepared
    print(f"Prepared training-only feature scaling and observation masks "
          f"in {time.perf_counter() - start:.1f} seconds", flush=True)

    model = TemporalCNN(X_train.shape[1] - 2, len(classes), args.channels,
                        architecture=args.architecture)
    criterion = nn.CrossEntropyLoss()
    training_criterion = criterion
    if args.lm_weight != 1.0:
        class_weights = torch.ones(len(classes), dtype=torch.float32)
        class_weights[index["LM"]] = args.lm_weight
        training_criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        order = torch.randperm(len(X_train))
        total_loss = 0.0
        for batch in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_train[batch])
            loss = training_criterion(logits, y_train[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        val_loss, val_accuracy, val_f1, _ = evaluate(
            model, X_val, y_val, args.batch_size, criterion, len(classes)
        )
        print(f"Epoch {epoch:2d}: train loss {total_loss / len(X_train):.4f}, "
              f"val loss {val_loss:.4f}, accuracy {val_accuracy:.3f}, "
              f"macro F1 {val_f1:.3f}, "
              f"{time.perf_counter() - epoch_start:.1f}s", flush=True)
        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {key: value.detach().clone()
                          for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Stopped after {args.patience} epochs without improvement")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    _, accuracy, macro_f1, predicted = evaluate(
        model, X_val, y_val, args.batch_size, criterion, len(classes)
    )
    majority = int(torch.bincount(y_train).argmax())
    baseline = float((y_val == majority).float().mean())
    print(f"\nTraining time including preparation: {time.perf_counter() - start:.1f} seconds")
    print(f"Best validation epoch: {best_epoch}")
    print(f"Majority-class validation accuracy ({classes[majority]}): {baseline:.3f}")
    print(f"Validation accuracy: {accuracy:.3f}")
    print(f"Validation macro F1: {macro_f1:.3f}")
    print(classification_report(
        y_val.numpy(), predicted, labels=np.arange(len(classes)),
        target_names=classes, zero_division=0
    ))
    if args.validation_report:
        assert subregion is not None and val_observed_windows is not None
        print_validation_diagnostics(y_val.numpy(), predicted, classes,
                                     subregion[val], val_observed_windows)
    if args.evaluate_test:
        assert X_test is not None and y_test is not None
        _, test_accuracy, test_f1, test_predicted = evaluate(
            model, X_test, y_test, args.batch_size, criterion, len(classes)
        )
        print(f"\nHeld-out test stands: {len(y_test):,}")
        print(f"Test accuracy: {test_accuracy:.3f}")
        print(f"Test macro F1: {test_f1:.3f}")
        print(classification_report(
            y_test.numpy(), test_predicted, labels=np.arange(len(classes)),
            target_names=classes, zero_division=0
        ))


if __name__ == "__main__":
    main()
