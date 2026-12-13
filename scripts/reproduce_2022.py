"""Reproduce the Metsaregister 2022 model results with one command.

Run from the repository root, in the project environment (requirements-2022.txt):

    python scripts/reproduce_2022.py                  # final model only: ~45 min on an RTX 2070S
    python scripts/reproduce_2022.py --with-xgboost   # + the XGBoost comparison: ~1 h more
    python scripts/reproduce_2022.py --all            # + 7- and 10-class models
    python scripts/reproduce_2022.py --experiments    # + ablation, learning curve, architecture search: ~1.5 h

Needs these inputs (the first is not in git; ask the team for it):
  data/intermediate/metsaregister_2022_sentinel2_split.parquet   (2.5 GB)
  data/intermediate/metsaregister_2022_stand_height_features.parquet
  data/intermediate/metsaregister_2022_stand_soil_features.parquet
  data/intermediate/metsaregister_2022_labels.parquet

A step whose output already exists is skipped (--force reruns everything).
The run rewrites the result tables under analysis/metsaregister_2022/best_models/,
so `git diff` shows any difference from the committed results. GPU training
is not bit-for-bit deterministic: expect differences of about 0.1 points.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
O = "outputs/metsaregister_2022"
B = "analysis/metsaregister_2022/best_models"
FEATURES = "data/processed/metsaregister_2022_features_v2.parquet"
INPUTS = ["data/intermediate/metsaregister_2022_sentinel2_split.parquet",
          "data/intermediate/metsaregister_2022_stand_height_features.parquet",
          "data/intermediate/metsaregister_2022_stand_soil_features.parquet",
          "data/intermediate/metsaregister_2022_labels.parquet"]


def transformer_runs():
    """The six six-class Transformers whose average is the final model."""
    runs = []
    for seed in (42, 1, 2):
        sfx = "" if seed == 42 else f"_seed{seed}"
        for name, extra in ((f"tf6{sfx}", ["--patience", "30"]),
                            (f"tf6_large{sfx}", ["--patience", "40", "--epochs", "40", "--width", "128",
                                                 "--layers", "3", "--lr", "1e-3"])):
            runs.append((f"Transformer {name}", f"{O}/{name}_predictions.parquet",
                         ["scripts/train_transformer_2022.py", "--classes", "6", "--seed", str(seed), *extra,
                          "--out-predictions", f"{O}/{name}_predictions.parquet",
                          "--out-run", f"{B}/{name}_run.json", "--checkpoint", f"{O}/{name}_model.pt"]))
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-xgboost", action="store_true", help="Also train the XGBoost comparison models.")
    ap.add_argument("--all", action="store_true", help="Also the 7-class and 10-class models.")
    ap.add_argument("--experiments", action="store_true",
                    help="Also the input ablation and learning curve (scripts/experiments_2022.py, quick "
                         "version: one seed; run that script with --seeds 42 1 2 --size both for the full one).")
    ap.add_argument("--device", default="cuda", help="XGBoost device: cuda (default) or cpu.")
    ap.add_argument("--force", action="store_true", help="Rerun steps whose output already exists.")
    args = ap.parse_args()
    if args.all:
        args.with_xgboost = True

    missing = [p for p in INPUTS if not (ROOT / p).exists()]
    if missing:
        sys.exit("Missing input files:\n  " + "\n  ".join(missing) +
                 "\nThe Sentinel-2 Parquet is not in git; get it from the team. The others come with `git pull`.")
    try:
        import torch
        if not torch.cuda.is_available():
            print("WARNING: PyTorch sees no CUDA GPU. Each Transformer will train on the CPU, for hours.")
    except ImportError:
        sys.exit("PyTorch is not installed; see requirements-2022.txt.")

    xgb = ["scripts/predict_2022_best_models.py", "--features-table", FEATURES, "--device", args.device]
    steps = [("Feature table", FEATURES, ["scripts/prepare_metsaregister_2022_features_v2.py"])]
    if args.with_xgboost:
        steps += [("XGBoost, 6 classes", f"{O}/fe6_predictions.csv", [*xgb, "--label-set", "6"]),
                  ("XGBoost, 6 classes, 32 measurements", f"{O}/fe6_all32_predictions.csv",
                   [*xgb, "--label-set", "6", "--all-measurements"])]
    steps += transformer_runs()
    if args.all:
        steps += [("XGBoost, 7 classes", f"{O}/fe_predictions.csv", xgb),
                  ("Transformer, 7 classes", f"{O}/tf_predictions.parquet",
                   ["scripts/train_transformer_2022.py", "--classes", "7", "--patience", "30"]),
                  ("Transformer, 10 classes", f"{O}/tf10_predictions.parquet",
                   ["scripts/train_transformer_2022.py", "--classes", "10", "--patience", "30"]),
                  ("Evaluate 7 classes", None, ["scripts/evaluate_2022_models.py", "--classes", "7"])]
    steps += [("Evaluate 6 classes", None, ["scripts/evaluate_2022_models.py", "--classes", "6"]),
              ("Robustness", None, ["scripts/robustness_2022.py"])]
    if args.experiments:
        steps += [("Input ablation and learning curve", None, ["scripts/experiments_2022.py"])]

    (ROOT / O).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, (name, output, cmd) in enumerate(steps, 1):
        if output and (ROOT / output).exists() and not args.force:
            print(f"[{i}/{len(steps)}] {name}: already done ({output})", flush=True)
            continue
        print(f"[{i}/{len(steps)}] {name} ... ({(time.time() - t0) / 60:.0f} min so far)", flush=True)
        subprocess.run([sys.executable, "-u", *cmd], cwd=ROOT, check=True)

    import pandas as pd
    r = pd.read_csv(ROOT / B / "cls6_model_comparison.csv")
    r = r[(r.split == "test") & (r.group == "all")][["model", "accuracy", "macro_f1", "composition_error_pp"]]
    print("\nTest results, 6 classes (committed final model: 79.39 % accuracy, 22.14 pp composition error):")
    print(r.round(3).to_string(index=False))
    print(f"\nDone in {(time.time() - t0) / 60:.0f} min. Report: analysis/metsaregister_2022/models_2022_report.md")


if __name__ == "__main__":
    main()
