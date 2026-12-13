"""Score every 2022 model on the same stands, and build the XGBoost + Transformer ensemble.

Inputs (all on the shared split in data/intermediate/metsaregister_2022_labels.parquet):
  outputs/metsaregister_2022/{s2,aux,fe}_predictions.csv   XGBoost EXP038/EXP076
  outputs/metsaregister_2022/tf_predictions.parquet        Transformer

The ensemble averages species probabilities (fe EXP038 hierarchy x
Transformer) and composition (fe EXP076 x Transformer composition head).
Both weights are chosen on the validation split only; the test split is
scored once with those weights.

--classes 7 (default) compares the 7-class models (s2, aux, fe and tf if
present); --classes 6 compares the six-class models without MUU (fe6, tf6)
and their ensemble. Outputs are prefixed cls7_ / cls6_:
analysis/metsaregister_2022/best_models/<p>_model_comparison.csv (val and
test, by stand group), <p>_ensemble_per_species.csv, <p>_ensemble_coverage.csv,
<p>_ensemble_weights.json and outputs/metsaregister_2022/<p>_ensemble_predictions.parquet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

SP7 = ["HB", "KS", "KU", "LM", "LV", "MA", "MUU"]
SP = SP7
PRED = Path("outputs/metsaregister_2022")
OUT = Path("analysis/metsaregister_2022/best_models")
S1_4 = {"Subregion1", "Subregion2", "Subregion3", "Subregion4"}


def comp_error(Y, P):
    return np.abs(Y - P).sum(1) / 2


def main():
    global SP
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--classes", type=int, choices=(6, 7), default=7)
    args = ap.parse_args()
    SP = SP7[:args.classes]
    tag = f"cls{args.classes}"
    target = "dominant6" if args.classes == 6 else "dominant"
    lab = pd.read_parquet("data/intermediate/metsaregister_2022_labels.parquet")
    lab = lab[lab.has_label & lab[target].notna() & lab.dataset_split.isin(["val", "test"])].set_index("id")
    lab["dominant"] = lab[target]
    Y = lab[SP7].to_numpy(float)
    models = {}  # name -> (labels, composition or None, probabilities or None)
    for prefix in (("fe6", "fe6_all32") if args.classes == 6 else ("s2", "aux", "fe")):
        f = PRED / f"{prefix}_predictions.csv"
        if not f.exists():
            continue
        cols = ["id", "exp038_pred"] + [f"exp076_pred_{s}" for s in SP7]
        head = pd.read_csv(f, nrows=0).columns
        probs = [f"exp038_prob_{s}" for s in SP] if f"exp038_prob_{SP[0]}" in head else []
        d = pd.read_csv(f, usecols=cols + probs, low_memory=False).set_index("id").reindex(lab.index)
        models[f"XGBoost {prefix}"] = (d["exp038_pred"].to_numpy(), d[[f"exp076_pred_{s}" for s in SP7]].to_numpy(float),
                                       d[probs].to_numpy(float) if probs else None)
    tf_file = PRED / ("tf6_predictions.parquet" if args.classes == 6 else "tf_predictions.parquet")
    if not tf_file.exists():
        print(f"{tf_file} missing: XGBoost models only, no ensemble")
        return report(lab, Y, models, tag)
    tf = pd.read_parquet(tf_file).set_index("id").reindex(lab.index)
    tp = tf[[f"tf_prob_{s}" for s in SP]].to_numpy(float)
    tc = tf[[f"tf_comp_{s}" for s in SP7]].to_numpy(float)
    models["Transformer"] = (np.array(SP)[tp.argmax(1)], tc, tp)
    # More Transformers: width 128 / 3 layers ("large") and seeds 1 and 2 of
    # both sizes (scripts/robustness_2022.py). On validation, the average of
    # all available runs beat any single run and any pair, so that average
    # is the Transformer that enters the XGBoost ensemble below.
    stem = tf_file.name.removesuffix("_predictions.parquet")
    extra = [f"{stem}_large", f"{stem}_seed1", f"{stem}_large_seed1", f"{stem}_seed2", f"{stem}_large_seed2"]
    probs, comps = [tp], [tc]
    for name in extra:
        f = PRED / f"{name}_predictions.parquet"
        if not f.exists():
            continue
        t = pd.read_parquet(f).set_index("id").reindex(lab.index)
        probs.append(t[[f"tf_prob_{s}" for s in SP]].to_numpy(float))
        comps.append(t[[f"tf_comp_{s}" for s in SP7]].to_numpy(float))
        if name.endswith("_large"):
            models["Transformer large"] = (np.array(SP)[probs[-1].argmax(1)], comps[-1], probs[-1])
    if len(probs) > 1:
        tp, tc = np.mean(probs, 0), np.mean(comps, 0)
        models[f"Transformer average ({len(probs)} runs)"] = (np.array(SP)[tp.argmax(1)], tc, tp)
    # Ensemble partner: XGBoost with the same 32 measurements as the
    # Transformer when that run exists, else the 14-mean recipe.
    xgb = next((m for m in ("XGBoost fe6_all32", "XGBoost fe6", "XGBoost fe")
                if m in models and models[m][2] is not None), None)
    assert np.isfinite(tp).all(), "missing Transformer predictions"
    if xgb is None:
        # No XGBoost run with class probabilities: the Transformer (average)
        # is the final model on its own. XGBoost got weight 0 anyway.
        print("no XGBoost run with probabilities: scoring the Transformers only")
        ens = list(models)[-1]
        (OUT / f"{tag}_ensemble_weights.json").write_text(json.dumps(dict(
            xgboost_weight_species=None, xgboost_weight_composition=None, chosen_on="no XGBoost run",
            final_model=ens), indent=2))
        report(lab, Y, models, tag)
        return ensemble_details(lab, models, ens, tp, tc, tag)
    assert np.isfinite(models[xgb][2]).all(), "missing XGBoost predictions"

    # ---- ensemble weights on validation only ----
    va = (lab.dataset_split == "val").to_numpy()
    y = lab["dominant"].to_numpy()
    xp, xc = models[xgb][2][:, :len(SP)], models[xgb][1]
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    acc_w = [((np.array(SP)[(w * xp[va] + (1 - w) * tp[va]).argmax(1)]) == y[va]).mean() for w in grid]
    err_w = [comp_error(Y[va], v * xc[va] + (1 - v) * tc[va]).mean() for v in grid]
    w, v = float(grid[int(np.argmax(acc_w))]), float(grid[int(np.argmin(err_w))])
    ep = w * xp + (1 - w) * tp
    ec = v * xc + (1 - v) * tc
    ens = f"Ensemble ({xgb} + Transformer)"
    models[ens] = (np.array(SP)[ep.argmax(1)], ec, ep)
    (OUT / f"{tag}_ensemble_weights.json").write_text(json.dumps(dict(
        xgboost_weight_species=w, xgboost_weight_composition=v, chosen_on="validation",
        val_accuracy_by_weight=dict(zip(grid.tolist(), np.round(acc_w, 5).tolist())),
        val_composition_error_by_weight=dict(zip(grid.tolist(), np.round(err_w, 4).tolist()))), indent=2))
    print(f"ensemble weights (val): species XGBoost {w}, composition XGBoost {v}")
    report(lab, Y, models, tag)
    ensemble_details(lab, models, ens, ep, ec, tag)


def report(lab, Y, models, tag):
    y = lab["dominant"].to_numpy()

    # ---- metrics on identical stands ----
    groups = {"all": np.ones(len(lab), bool),
              "single-species": (lab.stand_type == "single").to_numpy(),
              "mixed": (lab.stand_type == "mixed").to_numpy(),
              "benchmark population (S1-4, >=1 ha, >=80 %)":
                  (lab.subregion.isin(S1_4) & (lab.pindala >= 1) & (lab.dominant_share >= 80)).to_numpy(),
              "area <0.5 ha": (lab.pindala < 0.5).to_numpy(), "area >=2 ha": (lab.pindala >= 2).to_numpy()}
    for cl in ["A", "S", "N", "L", "K", "V", "Y"]:
        groups[f"development class {cl}"] = (lab.arengukl_kood == cl).to_numpy()
    rows = []
    for split in ("val", "test"):
        sm = (lab.dataset_split == split).to_numpy()
        for g, gm in groups.items():
            m = sm & gm
            if not m.any():
                continue
            for name, (pred, comp, _) in models.items():
                rows.append(dict(split=split, group=g, model=name, n=int(m.sum()),
                                 accuracy=(pred[m] == y[m]).mean() * 100,
                                 macro_f1=f1_score(y[m], pred[m], labels=SP, average="macro", zero_division=0),
                                 balanced_accuracy=balanced_accuracy_score(y[m], pred[m]) * 100,
                                 composition_error_pp=comp_error(Y[m], comp[m]).mean(),
                                 area_weighted_accuracy=np.average(pred[m] == y[m], weights=lab.pindala[m]) * 100))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"{tag}_model_comparison.csv", index=False)
    pd.set_option("display.width", 200)
    show = res[res.group.isin(["all", "single-species", "mixed", "benchmark population (S1-4, >=1 ha, >=80 %)"])]
    print(show.round(3).to_string(index=False))


def ensemble_details(lab, models, ens, ep, ec, tag):
    y = lab["dominant"].to_numpy()
    te = (lab.dataset_split == "test").to_numpy()
    pred = models[ens][0]
    pr, rc, f1, sup = precision_recall_fscore_support(y[te], pred[te], labels=SP, zero_division=0)
    pd.DataFrame(dict(species=SP, precision=pr, recall=rc, f1=f1, support=sup)).to_csv(
        OUT / f"{tag}_ensemble_per_species.csv", index=False)
    conf = ep.max(1)
    order = np.argsort(-conf[te])
    ok = (pred[te] == y[te])[order]
    cov = pd.DataFrame([dict(coverage_pct=c, min_probability=float(np.sort(conf[te])[::-1][int(te.sum() * c / 100) - 1]),
                             accuracy=ok[:int(te.sum() * c / 100)].mean() * 100) for c in (10, 25, 50, 60, 70, 80, 90, 100)])
    cov.to_csv(OUT / f"{tag}_ensemble_coverage.csv", index=False)
    print(cov.round(3).to_string(index=False))
    out = lab[["dataset_split", "subregion", "pindala", "arengukl_kood", "dominant", "dominant_share", "stand_type"]].copy()
    out["ensemble_pred"] = pred
    out["ensemble_confidence"] = conf
    for i, s in enumerate(SP7):
        out[f"ensemble_comp_{s}"] = ec[:, i]
    out.reset_index().to_parquet(PRED / f"{tag}_ensemble_predictions.parquet", index=False)


if __name__ == "__main__":
    main()
