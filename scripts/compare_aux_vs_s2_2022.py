"""Compare the Sentinel-2-only and the Sentinel-2 + aux runs on the same stands.

Reads outputs/metsaregister_2022/s2_predictions.csv (Sentinel-2 only) and
outputs/metsaregister_2022/aux_predictions.csv (+ canopy height,
elevation and soil). Scores out-of-sample stands only (test by default; also
validation). Writes analysis/metsaregister_2022/best_models/aux_vs_s2.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

PRED = Path("outputs/metsaregister_2022")
T = Path("analysis/metsaregister_2022/best_models")
S1_4 = {"Subregion1", "Subregion2", "Subregion3", "Subregion4"}
SPECIES = ["HB", "KS", "KU", "LM", "LV", "MA", "MUU"]
KEEP = ["id", "dataset_split", "subregion", "pindala", "arengukl_kood", "dominant", "dominant_share",
        "stand_type", "exp038_pred", "exp076_pred_dominant", "exp076_reassignment_error_pp"]


def scores(d, tag):
    y, p = d["dominant"], d[f"exp038_pred{tag}"]
    return {
        "acc": (y == p).mean() * 100,
        "macro_f1": f1_score(y, p, average="macro", labels=SPECIES, zero_division=0),
        "bal_acc": balanced_accuracy_score(y, p) * 100,
        "comp_err_pp": d[f"exp076_reassignment_error_pp{tag}"].mean(),
        "comp_top_acc": (y == d[f"exp076_pred_dominant{tag}"]).mean() * 100,
    }


def main():
    a = pd.read_csv(PRED / "s2_predictions.csv", usecols=KEEP, low_memory=False)
    b = pd.read_csv(PRED / "aux_predictions.csv", usecols=KEEP, low_memory=False)
    m = a.merge(b[["id", "exp038_pred", "exp076_pred_dominant", "exp076_reassignment_error_pp"]],
                on="id", suffixes=("", "_aux"))
    m = m[m["dominant"].notna()]
    rows = []
    for split in ["test", "val"]:
        d0 = m[m["dataset_split"] == split]
        cuts = {
            "all": d0,
            "single-species": d0[d0.stand_type == "single"],
            "mixed": d0[d0.stand_type == "mixed"],
            "single-species, >=1 ha": d0[(d0.stand_type == "single") & (d0.pindala >= 1)],
            "benchmark population (S1-4, >=1 ha, >=80 %)":
                d0[d0.subregion.isin(S1_4) & (d0.pindala >= 1) & (d0.dominant_share >= 80)],
            "area <0.5 ha": d0[d0.pindala < 0.5],
            "area >=5 ha": d0[d0.pindala >= 5],
        }
        for cl in ["A", "S", "N", "L", "K", "V", "Y"]:
            cuts[f"development class {cl}"] = d0[d0.arengukl_kood == cl]
        for sub in sorted(d0.subregion.dropna().unique()):
            cuts[sub] = d0[d0.subregion == sub]
        for name, d in cuts.items():
            if len(d) == 0:
                continue
            s0, s1 = scores(d, ""), scores(d, "_aux")
            c0 = d.dominant == d.exp038_pred
            c1 = d.dominant == d.exp038_pred_aux
            row = {"split": split, "cut": name, "n": len(d)}
            for k in s0:
                row[f"{k}_s2"], row[f"{k}_aux"], row[f"{k}_delta"] = s0[k], s1[k], s1[k] - s0[k]
            row["exp038_fixed"] = int((~c0 & c1).sum())
            row["exp038_broken"] = int((c0 & ~c1).sum())
            rows.append(row)
        # per-species F1
        for sp in SPECIES:
            f0 = f1_score(d0.dominant == sp, d0.exp038_pred == sp)
            f1 = f1_score(d0.dominant == sp, d0.exp038_pred_aux == sp)
            rows.append({"split": split, "cut": f"species {sp} (F1)", "n": int((d0.dominant == sp).sum()),
                         "macro_f1_s2": f0, "macro_f1_aux": f1, "macro_f1_delta": f1 - f0,
                         "acc_s2": np.nan, "acc_aux": np.nan,
                         "pred_count_s2": int((d0.exp038_pred == sp).sum()),
                         "pred_count_aux": int((d0.exp038_pred_aux == sp).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(T / "aux_vs_s2.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    cols = ["split", "cut", "n", "acc_s2", "acc_aux", "macro_f1_s2", "macro_f1_aux", "bal_acc_s2", "bal_acc_aux",
            "comp_err_pp_s2", "comp_err_pp_aux", "comp_top_acc_s2", "comp_top_acc_aux", "exp038_fixed",
            "exp038_broken", "pred_count_s2", "pred_count_aux"]
    print(out[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
