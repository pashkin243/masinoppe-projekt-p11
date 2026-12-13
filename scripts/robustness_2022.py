"""How reliable are the 2022 results? Seeds, confidence intervals, fair inputs, ten classes.

* Seed spread: the six-class Transformers (width 64 and width 128) trained
  with seeds 42, 1 and 2, alone and as pairs; plus the average of all six.
* 95 % bootstrap confidence intervals (1,000 resamples of test stands) and a
  paired comparison (McNemar) of the final model against XGBoost.
* Like-for-like inputs: XGBoost with the same 32 measurements per window as
  the Transformer (fe6_all32) against the 14-mean recipe (fe6).
* Ten classes (six main species + RE, SA, TA, VA): per-class scores, and the
  six main species compared with the six-class model on the same stands.

Model choices use validation only; test is reported for each. Writes
analysis/metsaregister_2022/best_models/robustness_*.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

PRED = Path("outputs/metsaregister_2022")
OUT = Path("analysis/metsaregister_2022/best_models")
SP6 = ["HB", "KS", "KU", "LM", "LV", "MA"]
SP7 = SP6 + ["MUU"]
SP10 = SP6 + ["RE", "SA", "TA", "VA"]
RNG = np.random.default_rng(42)


def tf_probs(name, classes, index):
    d = pd.read_parquet(PRED / f"{name}_predictions.parquet").set_index("id").reindex(index)
    return d[[f"tf_prob_{s}" for s in classes]].to_numpy(float), d[[f"tf_comp_{s}" for s in SP7]].to_numpy(float)


def xgb(name, index):
    d = pd.read_csv(PRED / f"{name}_predictions.csv", usecols=["id", "exp038_pred"]).set_index("id")
    return d["exp038_pred"].reindex(index).to_numpy()


def bootstrap_ci(correct, n=1000):
    idx = RNG.integers(0, len(correct), (n, len(correct)))
    acc = correct[idx].mean(1) * 100
    return np.percentile(acc, [2.5, 97.5])


def main():
    lab = pd.read_parquet("data/intermediate/metsaregister_2022_labels.parquet")
    lab = lab[lab.has_label & lab.dataset_split.isin(["val", "test"])].set_index("id")

    # ------------------------------------------------ six classes: seeds
    l6 = lab[lab.dominant6.notna()]
    y = l6.dominant6.to_numpy()
    Y = l6[SP7].to_numpy(float)
    split = l6.dataset_split.to_numpy()
    runs = {}
    for seed, suffix in ((42, ""), (1, "_seed1"), (2, "_seed2")):
        for size, base in (("small", "tf6"), ("large", "tf6_large")):
            f = PRED / f"{base}{suffix}_predictions.parquet"
            if f.exists():
                runs[(size, seed)] = tf_probs(f"{base}{suffix}", SP6, l6.index)
    rows = []

    def score(name, p, c, kind, seed):
        for s in ("val", "test"):
            m = split == s
            pred = np.array(SP6)[p[m].argmax(1)]
            rows.append(dict(model=name, kind=kind, seed=seed, split=s, accuracy=(pred == y[m]).mean() * 100,
                             macro_f1=f1_score(y[m], pred, labels=SP6, average="macro"),
                             composition_error_pp=(np.abs(Y[m] - c[m]).sum(1) / 2).mean()))

    for (size, seed), (p, c) in runs.items():
        score(f"Transformer {size}", p, c, "single", seed)
    for seed in (42, 1, 2):
        if ("small", seed) in runs and ("large", seed) in runs:
            p = (runs[("small", seed)][0] + runs[("large", seed)][0]) / 2
            c = (runs[("small", seed)][1] + runs[("large", seed)][1]) / 2
            score("Transformer pair", p, c, "pair", seed)
    allp = np.mean([v[0] for v in runs.values()], 0)
    allc = np.mean([v[1] for v in runs.values()], 0)
    score(f"Average of all {len(runs)} Transformers", allp, allc, "all", None)
    seeds = pd.DataFrame(rows)
    seeds.to_csv(OUT / "robustness_seeds.csv", index=False)
    summary = (seeds.groupby(["model", "split"])[["accuracy", "macro_f1", "composition_error_pp"]]
               .agg(["mean", "std", "min", "max", "count"]).round(3))
    summary.to_csv(OUT / "robustness_seed_summary.csv")
    print(summary.to_string())

    # ------------------- final model: CI, McNemar against XGBoost, inputs
    te = split == "test"
    final = np.array(SP6)[allp.argmax(1)]
    comp = []
    models = {f"Average of all {len(runs)} Transformers": final}
    for name in ("fe6", "fe6_all32"):
        if (PRED / f"{name}_predictions.csv").exists():
            models[f"XGBoost {name}"] = xgb(name, l6.index)
    base = final[te] == y[te]
    for name, pred in models.items():
        ok = pred[te] == y[te]
        lo, hi = bootstrap_ci(ok)
        b, c = int((base & ~ok).sum()), int((~base & ok).sum())  # final right / other right
        comp.append(dict(model=name, test_accuracy=ok.mean() * 100, ci95_low=lo, ci95_high=hi,
                         macro_f1=f1_score(y[te], pred[te], labels=SP6, average="macro"),
                         final_right_other_wrong=b, other_right_final_wrong=c,
                         mcnemar_z=(b - c) / np.sqrt(b + c) if b + c else np.nan))
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "robustness_final_vs_xgboost.csv", index=False)
    print("\n" + comp.round(3).to_string(index=False))

    # ------------------------------------------------------- ten classes
    f10 = PRED / "tf10_predictions.parquet"
    if f10.exists():
        l10 = lab[lab.dominant10.notna()]
        p10, _ = tf_probs("tf10", SP10, l10.index)
        pred10 = np.array(SP10)[p10.argmax(1)]
        y10 = l10.dominant10.to_numpy()
        t10 = (l10.dataset_split == "test").to_numpy()
        pr, rc, f1, sup = precision_recall_fscore_support(y10[t10], pred10[t10], labels=SP10, zero_division=0)
        per = pd.DataFrame(dict(species=SP10, precision=pr, recall=rc, f1=f1, support=sup,
                                predicted=[int((pred10[t10] == s).sum()) for s in SP10]))
        per.to_csv(OUT / "robustness_tf10_per_species.csv", index=False)
        print("\nten classes, test accuracy %.2f %%, macro F1 %.3f" % (
            (pred10[t10] == y10[t10]).mean() * 100, f1_score(y10[t10], pred10[t10], labels=SP10, average="macro")))
        print(per.round(3).to_string(index=False))
        # Same stands and same seed as the six-class small model.
        both = l10.index.intersection(l6.index[te])
        p6s = pd.Series(np.array(SP6)[runs[("small", 42)][0].argmax(1)], index=l6.index).reindex(both)
        p10s = pd.Series(pred10, index=l10.index).reindex(both)
        y6s, y10s = l6.dominant6.reindex(both), l10.dominant10.reindex(both)
        main = (y10s == y6s).to_numpy()  # stands whose label is a main species in both setups
        cmp = pd.DataFrame([dict(stands=int(main.sum()), six_class_accuracy=(p6s[main] == y6s[main]).mean() * 100,
                                 ten_class_accuracy=(p10s[main] == y10s[main]).mean() * 100,
                                 minor_species_stands=int((~main).sum()),
                                 ten_class_accuracy_on_minor=(p10s[~main] == y10s[~main]).mean() * 100)])
        cmp.to_csv(OUT / "robustness_tf10_vs_tf6.csv", index=False)
        print(cmp.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
