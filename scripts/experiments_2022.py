"""Transformer experiments on the 2022 stands: which inputs help, and does more data help?

Experiment groups (add one by adding an entry to EXPERIMENTS):
  ablation        stand-level inputs added one source at a time to the Sentinel-2 sequence
  learning_curve  train on 10, 25, 50 and 100 % of the training stands
  architecture    Transformer, bidirectional GRU and TempCNN on the same inputs, and their average
  tuning          Transformer hyperparameters, one change at a time from the final setting

Quick version (one seed, small model), ~1.5 h on an RTX 2070S:
    python scripts/experiments_2022.py
One group only:
    python scripts/experiments_2022.py --groups architecture tuning
Full version (three seeds, both model sizes), ~10 h (or one seed at a time):
    python scripts/experiments_2022.py --seeds 42 1 2 --size both
Only summarise runs that already exist:
    python scripts/experiments_2022.py --summary-only

Runs reuse the final model's Transformers (tf6*, from scripts/reproduce_2022.py)
where the setting is identical ("all inputs, all stands"), and skip runs whose
predictions already exist, so going from the quick to the full version only
trains what is missing. Every run uses the shared split; settings are compared on
validation and test, and nothing is selected on test.

Writes analysis/metsaregister_2022/best_models/experiments_<group>.csv (mean,
std and count over seeds per setting) and experiments_runs.csv (one row per run).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
O = Path("outputs/metsaregister_2022")
RUNS = O / "experiments"
B = Path("analysis/metsaregister_2022/best_models")
SP6 = ["HB", "KS", "KU", "LM", "LV", "MA"]
SP7 = SP6 + ["MUU"]

# name -> extra arguments for scripts/train_transformer_2022.py. "all" with the
# full training set is the final model's setting.
EXPERIMENTS = {
    "ablation": {
        "1 Sentinel-2 sequence only": ["--static", "none"],
        "2 + seasonal and signature features": ["--static", "derived"],
        "3 + canopy height and elevation": ["--static", "derived,height,elevation"],
        "4 + soil (no height)": ["--static", "derived,soil"],
        "5 all inputs": ["--static", "all"],
    },
    "learning_curve": {
        "10 % of training stands": ["--train-fraction", "0.1"],
        "25 % of training stands": ["--train-fraction", "0.25"],
        "50 % of training stands": ["--train-fraction", "0.5"],
        "100 % of training stands": [],
    },
    "architecture": {
        "Transformer": [],
        "GRU": ["--arch", "gru"],
        "TempCNN": ["--arch", "tempcnn", "--layers", "3"],
    },
    "tuning": {
        "a final setting (width 64, 2 layers, dropout 0.1, lr 2e-3)": [],
        "b narrower and shallower (width 32, 1 layer)": ["--width", "32", "--layers", "1"],
        "c deeper (4 layers)": ["--layers", "4"],
        "d wider (width 128)": ["--width", "128"],
        "e more dropout (0.25)": ["--dropout", "0.25"],
        "f lower learning rate (1e-3)": ["--lr", "1e-3"],
        "g species loss only (no composition head)": ["--comp-weight", "0"],
    },
}
# Groups whose settings are also averaged into one ensemble per size and seed.
ENSEMBLE_GROUPS = {"architecture": "average of all architectures"}
SIZES = {"small": ["--patience", "30"],
         "large": ["--patience", "40", "--epochs", "40", "--width", "128", "--layers", "3", "--lr", "1e-3"]}


def is_final_setting(extra):
    return extra in ([], ["--static", "all"])


def run_file(group, name, size, seed, extra):
    """Predictions file of one run; the final model's own runs where identical."""
    if is_final_setting(extra):
        sfx = "" if seed == 42 else f"_seed{seed}"
        return O / f"tf6{'_large' if size == 'large' else ''}{sfx}_predictions.parquet"
    slug = name.split(" ")[0]
    return RUNS / f"{group}_{slug}_{size}_s{seed}_predictions.parquet"


def score(path, lab):
    return score_frame(pd.read_parquet(ROOT / path), lab)


def score_frame(d, lab):
    d = d.merge(lab, on="id")
    rows = {}
    for split in ("val", "test"):
        s = d[d.dataset_split == split]
        pred = np.array(SP6)[s[[f"tf_prob_{c}" for c in SP6]].to_numpy().argmax(1)]
        y = s["dominant6"].to_numpy()
        comp = s[[f"tf_comp_{c}" for c in SP7]].to_numpy()
        rows[f"{split}_accuracy"] = (pred == y).mean() * 100
        rows[f"{split}_macro_f1"] = f1_score(y, pred, labels=SP6, average="macro")
        rows[f"{split}_composition_error_pp"] = (np.abs(comp - s[SP7].to_numpy()).sum(1) / 2).mean()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--size", choices=("small", "large", "both"), default="small")
    ap.add_argument("--summary-only", action="store_true", help="Train nothing; summarise existing runs.")
    args = ap.parse_args()
    sizes = ["small", "large"] if args.size == "both" else [args.size]
    (ROOT / RUNS).mkdir(parents=True, exist_ok=True)

    plan = [(g, n, size, seed, extra) for g in args.groups for n, extra in EXPERIMENTS[g].items()
            for size in sizes for seed in args.seeds]
    if not args.summary_only:
        todo = [p for p in plan if not (ROOT / run_file(*p)).exists()]
        print(f"{len(plan)} runs, {len(todo)} to train", flush=True)
        for i, (g, n, size, seed, extra) in enumerate(todo, 1):
            out = run_file(g, n, size, seed, extra)
            if is_final_setting(extra):
                sys.exit(f"{out} is missing: run scripts/reproduce_2022.py first (it trains the final model's runs)")
            print(f"[{i}/{len(todo)}] {g}: {n}, {size}, seed {seed}", flush=True)
            run_json = ROOT / str(out).replace("_predictions.parquet", "_run.json")
            r = subprocess.run([sys.executable, "-u", "scripts/train_transformer_2022.py", "--classes", "6",
                                "--seed", str(seed), *SIZES[size], *extra,
                                "--out-predictions", str(out), "--out-run", str(run_json),
                                "--checkpoint", str(out).replace("_predictions.parquet", "_model.pt")],
                               cwd=ROOT, stdout=subprocess.DEVNULL)
            if r.returncode:
                # On Windows the GRU run can crash while the process shuts down
                # (0xC0000409), after it has written everything. The run JSON is
                # written last, so its presence means the run finished.
                if (ROOT / out).exists() and run_json.exists():
                    print(f"  exit code {r.returncode} after the run finished; outputs are complete", flush=True)
                else:
                    sys.exit(f"run failed with exit code {r.returncode}: {g}: {n}, {size}, seed {seed}")

    lab = pd.read_parquet(ROOT / "data/intermediate/metsaregister_2022_labels.parquet",
                          columns=["id", "dominant6", *SP7])
    lab = lab[lab.dominant6.notna()]
    runs = []
    for g, n, size, seed, extra in plan:
        f = run_file(g, n, size, seed, extra)
        if (ROOT / f).exists():
            runs.append(dict(group=g, setting=n, size=size, seed=seed, file=str(f), **score(f, lab)))
    for g, ens_name in ENSEMBLE_GROUPS.items():
        if g not in args.groups:
            continue
        for size in sizes:
            for seed in args.seeds:
                files = [run_file(g, n, size, seed, e) for n, e in EXPERIMENTS[g].items()]
                if not all((ROOT / f).exists() for f in files):
                    continue
                frames = [pd.read_parquet(ROOT / f).set_index("id").sort_index() for f in files]
                avg = frames[0].copy()
                num = [c for c in avg.columns if c.startswith(("tf_prob_", "tf_comp_"))]
                avg[num] = sum(f[num] for f in frames) / len(frames)
                runs.append(dict(group=g, setting=ens_name, size=size, seed=seed, file="(average)",
                                 **score_frame(avg.reset_index(), lab)))
    runs = pd.DataFrame(runs)
    if runs.empty:
        sys.exit("no runs to summarise")
    old = ROOT / B / "experiments_runs.csv"
    if old.exists():  # keep runs of other groups, sizes or seeds from earlier calls
        prev = pd.read_csv(old)
        key = ["group", "setting", "size", "seed"]
        runs = pd.concat([prev[~prev.set_index(key).index.isin(runs.set_index(key).index)], runs])
    runs = runs.sort_values(["group", "setting", "size", "seed"])
    runs.to_csv(old, index=False)
    metrics = [c for c in runs.columns if c.startswith(("val_", "test_"))]
    for g, d in runs.groupby("group"):
        summary = d.groupby(["setting", "size"])[metrics].agg(["mean", "std", "count"]).round(3)
        summary.columns = ["_".join(c) for c in summary.columns]
        summary.to_csv(ROOT / B / f"experiments_{g}.csv")
        show = d.groupby(["setting", "size"])[["val_accuracy", "test_accuracy", "test_composition_error_pp"]].agg(
            ["mean", "count"]).round(2)
        print(f"\n{g}\n{show.to_string()}")


if __name__ == "__main__":
    main()
