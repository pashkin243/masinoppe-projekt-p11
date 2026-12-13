"""Run the best stand models on the whole Metsaregister 2022 Sentinel-2 dataset.

Models (best in analysis/pca_benchmark/sentinel2_pca_benchmark.md):
  * EXP038 - 4-stage hierarchical XGBoost, dominant species (7 classes)
  * EXP076 - multi-output XGBoost, species composition (7 groups, %)

The recipes are copied from TreeSpecies/experiments (same 14 mean features per
10-day window, same 18 species-signature meta-features, same hierarchy,
oversampling, median imputation and XGBoost settings, random_state=42).
Differences, forced by the data: by default no height/soil inputs (their
meta-features are all-NaN and dropped); with --aux, canopy height, elevation
and soil from scripts/prepare_stand_aux_features_2022.py (see load_aux) and
outputs prefixed aux_ instead of s2_; no clearcut-overlap
filter (only computed for the old split), trained on the 2022 subregion split
(all 8 subregions), XGBoost on CUDA when available.

Protocol (as in the experiments): train -> validation; train+val -> test.
Every stand gets a prediction: validation stands from the train-only model,
test and train stands from the train+val model (train/val flagged in-sample).

Labels: layer '1' composition if it sums to 100, else layer '-' (the dataset's
selection rule), species pooled into HB KS KU LM LV MA MUU. Dominant species =
largest pooled share (ties -> first in that order). Single-species stand:
dominant share >= 80 % (the old project's purity threshold); mixed: < 80 %.

Outputs:
  analysis/metsaregister_2022/best_models/<prefix>_*.csv|json   (metrics, committed)
  outputs/metsaregister_2022/<prefix>_predictions.csv           (one row per stand, not in git)
Report: analysis/metsaregister_2022/best_models_report.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyogrio
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support, r2_score)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

TREESPECIES = Path(r"C:\Users\ADMIN\Documents\GitHub\TreeSpecies")
SPECIES_7 = ["HB", "KS", "KU", "LM", "LV", "MA", "MUU"]
TS_FEATURE_COLS = ["B2_mean", "B3_mean", "B4_mean", "B5_mean", "B6_mean", "B7_mean", "B8_mean",
                   "B8A_mean", "B11_mean", "B12_mean", "NDVI_mean", "NDRE_mean", "NDMI_mean", "NBR_mean"]
PURE_THRESHOLD = 80.0
CLASSES = list(SPECIES_7)  # classifier labels; six without MUU with --label-set 6

# ---- EXP038 settings (verbatim) ----
SAMPLING_STRATEGY = {"HB": 1200, "LM": 1200, "KU": 1600, "LV": 2000, "MUU": 500}
SAMPLING_STRATEGY_STAGE1 = {"MUU": 500}
GROUP_MAP = {"KU": "CONIFER", "MA": "CONIFER", "HB": "DECIDUOUS", "KS": "DECIDUOUS",
             "LM": "DECIDUOUS", "LV": "DECIDUOUS", "MUU": "MUU"}
CONIFER_SPECIES = {"KU", "MA"}
DECIDUOUS_SPECIES = {"HB", "KS", "LM", "LV"}
REST_OF_DECIDUOUS_SPECIES = {"HB", "KS", "LM"}
XGB_KWARGS = dict(n_estimators=400, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)


def windows(year=2025):
    from datetime import date, timedelta
    s, e, out = date(year, 1, 1), date(year, 12, 31), []
    while s < e:
        out.append(s.isoformat())
        s = min(s + timedelta(days=10), e)
    return out


WINDOWS = windows()


# =============== feature engineering (EXP038/EXP076, verbatim logic) ===============
def safe_mean(df, cols):
    existing = [c for c in cols if c in df.columns]
    return df[existing].mean(axis=1) if existing else np.nan


def safe_diff(df, late, early):
    return df[late] - df[early] if late in df.columns and early in df.columns else np.nan


def add_species_signature_features(df):
    f = {}
    # EXP038 definitions; all-NaN (and dropped) when no canopy height is given.
    if "height_max" in df.columns and "height_std" in df.columns:
        f["HB_height_index"] = df["height_max"] + df["height_std"]
        f["HB_height_product"] = df["height_max"] * df["height_std"]
    else:
        f["HB_height_index"] = np.nan
        f["HB_height_product"] = np.nan
    if "height_std" in df.columns and "height_mean" in df.columns:
        f["HB_structure_ratio"] = df["height_std"] / (df["height_mean"] + 1)
    else:
        f["HB_structure_ratio"] = np.nan
    f["HB_spring_index"] = safe_mean(df, ["NDVI_mean_2025_05_01", "NDMI_mean_2025_05_01", "NBR_mean_2025_05_01"])
    f["HB_autumn_ndre"] = safe_mean(df, ["NDRE_mean_2025_09_28", "NDRE_mean_2025_10_08", "NDRE_mean_2025_10_18"])
    f["KS_moisture_index"] = safe_mean(df, ["NDMI_mean_2025_09_28", "NDRE_mean_2025_09_28", "B11_mean_2025_09_28"])
    f["KU_winter_index"] = safe_mean(df, ["B11_mean_2025_02_20", "B12_mean_2025_02_20", "NDVI_mean_2025_02_20"])
    f["KU_autumn_index"] = safe_mean(df, ["NDRE_mean_2025_09_28", "NDVI_mean_2025_10_18", "NDMI_mean_2025_09_28"])
    f["LM_autumn_index"] = safe_mean(df, ["NDRE_mean_2025_09_28", "NDVI_mean_2025_09_28", "B8_mean_2025_09_28", "B7_mean_2025_09_28"])
    f["LV_july_index"] = safe_mean(df, ["B6_mean_2025_07_20", "B7_mean_2025_07_20", "B8_mean_2025_07_20", "B8A_mean_2025_07_20"])
    f["LV_july_swir_index"] = safe_mean(df, ["B11_mean_2025_07_20", "B12_mean_2025_07_20"])
    f["MA_spring_nir"] = safe_mean(df, ["B8_mean_2025_05_01", "B8A_mean_2025_05_01", "B6_mean_2025_05_01", "NDVI_mean_2025_05_01"])
    f["NDVI_change_spring"] = safe_diff(df, "NDVI_mean_2025_05_21", "NDVI_mean_2025_04_11")
    f["NDVI_change_summer"] = safe_diff(df, "NDVI_mean_2025_07_20", "NDVI_mean_2025_05_21")
    f["NDVI_change_autumn"] = safe_diff(df, "NDVI_mean_2025_10_18", "NDVI_mean_2025_09_08")
    f["NDRE_change_autumn"] = safe_diff(df, "NDRE_mean_2025_10_18", "NDRE_mean_2025_09_08")
    f["NDMI_change_autumn"] = safe_diff(df, "NDMI_mean_2025_10_18", "NDMI_mean_2025_09_08")
    f["NBR_change_autumn"] = safe_diff(df, "NBR_mean_2025_10_18", "NBR_mean_2025_09_08")
    meta = pd.DataFrame({k: (v if isinstance(v, pd.Series) else pd.Series(v, index=df.index)) for k, v in f.items()})
    return pd.concat([df, meta.astype("float32")], axis=1)


def manual_oversample(X, y, sampling_strategy, random_state=42):
    """TreeSpecies src/models/sampling.py, by index instead of frame copies."""
    parts = []
    for cls, idx in pd.Series(np.arange(len(y)), index=y.values).groupby(level=0):
        idx = idx.to_numpy()
        target = sampling_strategy.get(cls, len(idx))
        if target > len(idx):
            idx = pd.Series(idx).sample(n=target, replace=True, random_state=random_state).to_numpy()
        parts.append(idx)
    order = pd.Series(np.concatenate(parts)).sample(frac=1, random_state=random_state).to_numpy()
    return X.iloc[order], y.iloc[order]


# =============== EXP038 hierarchy (verbatim logic) ===============
def fit_xgb_stage(X, y, kwargs):
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    model = XGBClassifier(**kwargs)
    model.fit(X, y_enc, sample_weight=compute_sample_weight("balanced", y_enc))
    return model, le


def _stage(X, y, strategy, kwargs):
    Xo, yo = manual_oversample(X, y, strategy)
    imp = SimpleImputer(strategy="median")
    Xi = imp.fit_transform(Xo).astype(np.float32)
    model, le = fit_xgb_stage(Xi, yo.to_numpy(), kwargs)
    return model, imp, le


def train_hierarchical(X, y, kwargs):
    m = {}
    m["stage1"], m["imputer1"], m["le1"] = _stage(X, y.map(GROUP_MAP), SAMPLING_STRATEGY_STAGE1, kwargs)
    c = y.isin(CONIFER_SPECIES).to_numpy()
    m["stage2a"], m["imputer2a"], m["le2a"] = _stage(X[c], y[c], SAMPLING_STRATEGY, kwargs)
    d = y.isin(DECIDUOUS_SPECIES).to_numpy()
    ylv = y[d].map(lambda s: "LV" if s == "LV" else "REST")
    m["stage2bi"], m["imputer2bi"], m["le2bi"] = _stage(X[d], ylv, {"LV": SAMPLING_STRATEGY.get("LV", 2000)}, kwargs)
    r = y.isin(REST_OF_DECIDUOUS_SPECIES).to_numpy()
    m["stage2bii"], m["imputer2bii"], m["le2bii"] = _stage(X[r], y[r], SAMPLING_STRATEGY, kwargs)
    return m


def _predict(model, imp, le, X):
    return le.inverse_transform(model.predict(imp.transform(X).astype(np.float32)))


def predict_hierarchical(X, m):
    group = _predict(m["stage1"], m["imputer1"], m["le1"], X)
    final = np.empty(len(X), dtype=object)
    c = group == "CONIFER"
    if c.any():
        final[c] = _predict(m["stage2a"], m["imputer2a"], m["le2a"], X[c])
    d = np.flatnonzero(group == "DECIDUOUS")
    if d.size:
        lv = _predict(m["stage2bi"], m["imputer2bi"], m["le2bi"], X.iloc[d])
        final[d[lv == "LV"]] = "LV"
        rest = d[lv != "LV"]
        if rest.size:
            final[rest] = _predict(m["stage2bii"], m["imputer2bii"], m["le2bii"], X.iloc[rest])
    final[group == "MUU"] = "MUU"
    return final, group


def _proba(model, imp, le, X):
    p = model.predict_proba(imp.transform(X).astype(np.float32))
    return {c: p[:, i] for i, c in enumerate(le.classes_)}


def predict_hierarchical_proba(X, m):
    """Species probabilities from the hierarchy: P(group) x P(species | group).

    Used for ensembling and confidence only; the EXP038 label itself still
    comes from predict_hierarchical (stage-by-stage argmax), as in the original.
    """
    g = _proba(m["stage1"], m["imputer1"], m["le1"], X)
    c = _proba(m["stage2a"], m["imputer2a"], m["le2a"], X)
    lv = _proba(m["stage2bi"], m["imputer2bi"], m["le2bi"], X)
    rest = _proba(m["stage2bii"], m["imputer2bii"], m["le2bii"], X)
    out = np.zeros((len(X), len(SPECIES_7)), dtype=np.float32)
    for i, s in enumerate(SPECIES_7):
        if s in CONIFER_SPECIES:
            out[:, i] = g["CONIFER"] * c[s]
        elif s == "LV":
            out[:, i] = g["DECIDUOUS"] * lv["LV"]
        elif s in REST_OF_DECIDUOUS_SPECIES:
            out[:, i] = g["DECIDUOUS"] * lv["REST"] * rest[s]
        else:
            out[:, i] = g.get("MUU", 0.0)
    return out / out.sum(1, keepdims=True)


# =============== EXP076 ===============
def renormalize(pred):
    pred = np.clip(pred, 0, None)
    s = pred.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return pred / s * 100.0


def fit_composition(X, Y, kwargs):
    imp = SimpleImputer(strategy="median")
    Xi = imp.fit_transform(X).astype(np.float32)
    model = MultiOutputRegressor(XGBRegressor(**kwargs), n_jobs=1)
    model.fit(Xi, Y)
    return model, imp


def predict_composition(model, imp, X):
    return renormalize(model.predict(imp.transform(X).astype(np.float32)))


# =============== data ===============
def species_group(code):
    return code if code in SPECIES_7[:-1] else "MUU"


def load_labels(path, ids):
    wanted = set(ids.tolist())
    parts = []
    for chunk in pd.read_csv(path, usecols=["eraldis_id", "rinne_kood", "puuliik_kood", "osakaal"],
                             dtype={"eraldis_id": "string", "rinne_kood": "string", "puuliik_kood": "string"},
                             chunksize=2_000_000):
        chunk = chunk[chunk["rinne_kood"].isin(["1", "-"])]
        chunk = chunk.assign(id=pd.to_numeric(chunk["eraldis_id"], errors="coerce"))
        chunk = chunk[chunk["id"].isin(wanted)]
        parts.append(chunk[["id", "rinne_kood", "puuliik_kood", "osakaal"]])
    comp = pd.concat(parts, ignore_index=True)
    comp["id"] = comp["id"].astype(np.int64)
    sums = comp.groupby(["id", "rinne_kood"])["osakaal"].sum().unstack()
    layer = pd.Series(np.where(sums.get("1") == 100, "1", np.where(sums.get("-") == 100, "-", "")),
                      index=sums.index)
    comp = comp.merge(layer.rename("use").reset_index(), on="id")
    comp = comp[comp["rinne_kood"] == comp["use"]]
    comp["sp"] = comp["puuliik_kood"].map(species_group)
    shares = comp.pivot_table(index="id", columns="sp", values="osakaal", aggfunc="sum", fill_value=0)
    shares = shares.reindex(columns=SPECIES_7, fill_value=0).astype("float32")
    n_species = comp.groupby("id")["puuliik_kood"].nunique()
    return shares, layer, n_species


EXTRA_MEASUREMENTS = ["EVI_mean", "CIRE_mean"] + [f"{b}_median" for b in (
    "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "NDVI", "NDRE", "NDMI", "NBR", "EVI", "CIRE")]


def load_features(parquet, stand_ids, measurements=TS_FEATURE_COLS):
    cols = ["id", "date_from"] + list(measurements)
    t = pq.read_table(parquet, columns=cols)
    ids = pd.to_numeric(t.column("id").to_pandas(), errors="coerce").astype(np.int64).to_numpy()
    win = t.column("date_from").to_pandas().str[:10].map({w: i for i, w in enumerate(WINDOWS)}).to_numpy()
    pos = pd.Index(stand_ids).get_indexer(ids)
    keep = (pos >= 0) & ~pd.isna(win)
    arr = np.full((len(stand_ids), len(WINDOWS), len(measurements)), np.nan, dtype=np.float32)
    vals = np.column_stack([t.column(c).to_numpy(zero_copy_only=False) for c in measurements]).astype(np.float32)
    arr[pos[keep], win[keep].astype(int)] = vals[keep]
    names = [f"{f}_{w.replace('-', '_')}" for w in WINDOWS for f in measurements]
    df = pd.DataFrame(arr.reshape(len(stand_ids), -1), columns=names)
    usable_windows = np.isfinite(arr[:, :, 0]).sum(1)
    return df, usable_windows


AUX_HEIGHT_MAP = {  # EXP038 auxiliary names <- 2022 canopy-height columns (nDSM 2020-2023)
    "canopy_mean_m": "height_mean", "canopy_p50_m": "height_median", "canopy_sd_m": "height_std",
    "canopy_max_m": "height_max",
}
AUX_EXTRA_NUMERIC = ["canopy_p90_m", "canopy_cover_2m_pct", "elevation_mean_m", "elevation_sd_m",
                     "soil_coverage_pct", "sand1", "silt1", "clay1", "soc1"]


def load_aux(height_csv, soil_csv, stand_ids):
    """Elevation, canopy height and soil aligned to stand_ids.

    EXP038 used canopy height_mean/median/std/min/max and a one-hot soil type.
    Here: the same height statistics from the nDSM (no minimum; it is almost
    always 0 because the nDSM stores heights below 2 m as 0), plus the 90th
    percentile and canopy cover, the team's elevation and soil texture, and
    the EstSoil-EH dominant soil type one-hot encoded ('MISSING' where the
    soil map has no data), as encode_categoricals_consistently does.
    """
    read = lambda p: pd.read_csv(p) if Path(p).suffix == ".csv" else pd.read_parquet(p)
    h, s = read(height_csv), read(soil_csv)
    a = h.merge(s, on="id", how="outer").set_index("id").reindex(stand_ids)
    num = a[list(AUX_HEIGHT_MAP) + AUX_EXTRA_NUMERIC].rename(columns=AUX_HEIGHT_MAP).astype("float32")
    soil = pd.get_dummies(a["dominant_soil_type"].fillna("MISSING").astype(str), prefix="soil_type",
                          dtype="float32")
    return pd.concat([num, soil], axis=1).reset_index(drop=True)


# =============== metrics ===============
def cls_metrics(y, p):
    if len(y) == 0:
        return {}
    return dict(n=len(y), accuracy=accuracy_score(y, p), balanced_accuracy=balanced_accuracy_score(y, p),
                macro_f1=f1_score(y, p, labels=CLASSES, average="macro", zero_division=0),
                weighted_f1=f1_score(y, p, labels=CLASSES, average="weighted", zero_division=0),
                kappa=cohen_kappa_score(y, p) if len(set(y)) > 1 else np.nan)


def comp_metrics(Y, P, area=None):
    if len(Y) == 0:
        return {}
    err = np.abs(Y - P)
    reassign = err.sum(1) / 2
    out = dict(n=len(Y), mae_pp=err.mean(), reassignment_error_pp=reassign.mean(),
               reassignment_error_median_pp=np.median(reassign),
               largest_share_accuracy=(Y.argmax(1) == P.argmax(1)).mean())
    if area is not None:
        out["reassignment_error_area_weighted_pp"] = np.average(reassign, weights=area)
    for i, s in enumerate(SPECIES_7):
        out[f"mae_{s}"] = err[:, i].mean()
        present = Y[:, i] > 0
        out[f"mae_{s}_where_present"] = err[present, i].mean() if present.any() else np.nan
        out[f"r2_{s}"] = r2_score(Y[:, i], P[:, i]) if Y[:, i].std() > 0 else np.nan
    return out


META_COLUMNS = ["id", "subregion", "dataset_split", "pindala", "peapuuliik_kood", "keskm_vanus", "arengukl_kood",
                *SPECIES_7, "label_layer", "n_species_records", "has_label", "dominant", "dominant_share",
                "stand_type", "n_groups_present"]


def build_meta(args, log):
    """Stand list, split and seven-group labels, one row per stand.

    By default from the shared labels table in git (scripts/export_labels_2022.py
    builds it with this same logic), so no TreeSpecies checkout is needed. With
    --from-source, or when that table is missing, rebuilt from the split
    GeoPackage and the composition CSV.
    """
    if args.labels and args.labels.exists() and not args.from_source:
        meta = pd.read_parquet(args.labels, columns=META_COLUMNS)
        log(f"labels from {args.labels}: {len(meta):,} stands")
        return meta
    meta = pyogrio.read_dataframe(args.split, read_geometry=False,
                                  columns=["id", "subregion", "dataset_split", "pindala", "peapuuliik_kood",
                                           "keskm_vanus", "arengukl_kood"])
    meta["id"] = pd.to_numeric(meta["id"]).astype(np.int64)
    log(f"split stands: {len(meta):,}")
    shares, layer, n_species = load_labels(args.composition, meta["id"])
    meta = meta.join(shares, on="id")
    meta["label_layer"] = layer.reindex(meta["id"]).to_numpy()
    meta["n_species_records"] = n_species.reindex(meta["id"]).to_numpy()
    meta["has_label"] = meta[SPECIES_7].notna().all(axis=1) & (meta[SPECIES_7].sum(axis=1).round() == 100)
    Yall = meta[SPECIES_7].to_numpy(dtype=np.float32)
    dom_idx = np.where(meta["has_label"], np.nan_to_num(Yall, nan=-1).argmax(1), -1)
    meta["dominant"] = np.where(dom_idx >= 0, np.array(SPECIES_7, dtype=object)[np.clip(dom_idx, 0, 6)], None)
    meta["dominant_share"] = np.where(meta["has_label"], np.nanmax(np.nan_to_num(Yall, nan=-1), axis=1), np.nan)
    meta["stand_type"] = np.where(meta["dominant_share"] >= PURE_THRESHOLD, "single", "mixed")
    meta.loc[~meta["has_label"], "stand_type"] = None
    meta["n_groups_present"] = (Yall > 0).sum(1)
    return meta[META_COLUMNS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=Path("data/intermediate/metsaregister_2022_sentinel2_split.parquet"))
    ap.add_argument("--labels", type=Path, default=Path("data/intermediate/metsaregister_2022_labels.parquet"),
                    help="Shared labels and split (default). --split and --composition are read only with "
                         "--from-source or when this file is missing.")
    ap.add_argument("--from-source", action="store_true",
                    help="Rebuild the labels from the TreeSpecies split GeoPackage and composition CSV.")
    ap.add_argument("--split", type=Path, default=TREESPECIES / "data/processed/Metsaregister_2022_valid_split.gpkg")
    ap.add_argument("--composition", type=Path, default=TREESPECIES / "data/intermediate/Metsaregister_Eraldise_Koosseisud.csv")
    ap.add_argument("--out-tables", type=Path, default=Path("analysis/metsaregister_2022/best_models"))
    ap.add_argument("--out-predictions", type=Path, default=Path("outputs/metsaregister_2022"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--aux", action="store_true",
                    help="Add elevation, canopy height and soil (scripts/prepare_stand_aux_features_2022.py).")
    ap.add_argument("--aux-height", type=Path,
                    default=Path("data/intermediate/metsaregister_2022_stand_height_features.parquet"))
    ap.add_argument("--aux-soil", type=Path,
                    default=Path("data/intermediate/metsaregister_2022_stand_soil_features.parquet"))
    ap.add_argument("--features-table", type=Path, default=None,
                    help="Per-stand feature table (e.g. data/processed/metsaregister_2022_features_v2.parquet) "
                         "used instead of --parquet/--aux; it already holds the 10-day means and aux features.")
    ap.add_argument("--all-measurements", action="store_true",
                    help="Also use the 18 per-window measurements the Transformer sees but EXP038 does not "
                         "(EVI and CIRE means and all medians), for a like-for-like input comparison.")
    ap.add_argument("--label-set", type=int, choices=(6, 7), default=7,
                    help="7: HB KS KU LM LV MA MUU. 6: no MUU class; the dominant species is the largest of "
                         "the six main species, and pure-MUU stands are left out. Composition keeps 7 groups.")
    ap.add_argument("--prefix", default=None,
                    help="Output file prefix (default s2, aux with --aux, fe with --features-table).")
    ap.add_argument("--metrics-only", action="store_true",
                    help="Recompute the evaluation tables from an existing <prefix>_predictions.csv")
    args = ap.parse_args()
    if args.prefix is None:
        args.prefix = "fe" if args.features_table else "aux" if args.aux else "s2"
        if args.label_set == 6:
            args.prefix += "6"
        if args.all_measurements:
            args.prefix += "_all32"
    if args.label_set == 6:
        CLASSES[:] = SPECIES_7[:6]
    args.out_tables.mkdir(parents=True, exist_ok=True)
    args.out_predictions.mkdir(parents=True, exist_ok=True)
    if args.metrics_only:
        out = pd.read_csv(args.out_predictions / f"{args.prefix}_predictions.csv", low_memory=False)
        # Keep the training-run metadata. Recomputed metrics can differ from the
        # training run's by ~1e-7, because predictions are re-read from CSV.
        run_json = args.out_tables / f"{args.prefix}_run.json"
        prev = json.loads(run_json.read_text(encoding="utf-8")) if run_json.exists() else {}
        extra = {k: prev[k] for k in ("features", "features_train_val", "device", "training_seconds") if k in prev}
        write_metrics(out, args, extra)
        return
    kwargs = dict(XGB_KWARGS, device=args.device, tree_method="hist")
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)

    meta = build_meta(args, log)
    Yall = meta[SPECIES_7].to_numpy(dtype=np.float32)
    if args.label_set == 6:
        Y6 = np.nan_to_num(Yall[:, :6])
        has6 = meta["has_label"].to_numpy() & (Y6.sum(1) > 0)
        log(f"six-class labels: {int((meta['dominant'] == 'MUU').sum()):,} MUU-dominant stands relabelled, "
            f"{int((meta['has_label'] & ~has6).sum()):,} pure-MUU stands left out")
        meta["has_label"] = has6
        meta["dominant"] = np.where(has6, np.array(SPECIES_7[:6], dtype=object)[Y6.argmax(1)], None)
    log(f"labelled stands: {int(meta['has_label'].sum()):,}; single {int((meta['stand_type'] == 'single').sum()):,}, "
        f"mixed {int((meta['stand_type'] == 'mixed').sum()):,}")

    if args.features_table:
        X = pd.read_parquet(args.features_table)
        X["id"] = X["id"].astype(np.int64)
        X = X.set_index("id").reindex(meta["id"].to_numpy()).reset_index(drop=True)
        meta["usable_windows"] = X.pop("usable_windows").fillna(0).astype(int).to_numpy()
        X = X.astype(np.float32)
        log(f"feature table {args.features_table}: {X.shape[1]} columns")
    else:
        X, usable = load_features(args.parquet, meta["id"].to_numpy())
        meta["usable_windows"] = usable
    if args.all_measurements:
        extra, _ = load_features(args.parquet, meta["id"].to_numpy(), EXTRA_MEASUREMENTS)
        X = pd.concat([X, extra], axis=1)
        del extra
        log(f"added {len(EXTRA_MEASUREMENTS)} measurements per window: {X.shape[1]} columns")
    if args.aux and not args.features_table:
        aux = load_aux(args.aux_height, args.aux_soil, meta["id"].to_numpy())
        log(f"aux features: {aux.shape[1]}; missing per column (max) {int(aux.isna().sum().max()):,}")
        X = pd.concat([X, aux], axis=1)
    if not args.features_table:  # the table already has (period-averaged) signature features
        X = add_species_signature_features(X)
    if X.columns.duplicated().any():
        raise ValueError(f"duplicate feature names: {X.columns[X.columns.duplicated()].tolist()[:5]}")
    log(f"features: {X.shape}")

    lab = meta["has_label"].to_numpy()
    tr = lab & (meta["dataset_split"] == "train").to_numpy()
    va = lab & (meta["dataset_split"] == "val").to_numpy()
    te = lab & (meta["dataset_split"] == "test").to_numpy()
    keep_cols = X.columns[X[tr].notna().any()].tolist()  # drop_all_nan_train_columns
    X = X[keep_cols]
    log(f"features after dropping all-NaN train columns: {len(keep_cols)}; train {tr.sum():,} val {va.sum():,} test {te.sum():,}")
    y = meta["dominant"]
    Y = meta[SPECIES_7].to_numpy(dtype=np.float32)

    pred_dom = np.full(len(meta), None, dtype=object)
    pred_grp = np.full(len(meta), None, dtype=object)
    pred_comp = np.full((len(meta), 7), np.nan, dtype=np.float32)
    pred_prob = np.full((len(meta), 7), np.nan, dtype=np.float32)
    source = np.full(len(meta), "", dtype=object)

    # ---- train-only -> val ----
    log("EXP038 train -> val")
    m = train_hierarchical(X[tr], y[tr], kwargs)
    pred_dom[va], pred_grp[va] = predict_hierarchical(X[va], m)
    pred_prob[va] = predict_hierarchical_proba(X[va], m)
    del m
    log("EXP076 train -> val")
    cm, ci = fit_composition(X[tr], Y[tr], kwargs)
    pred_comp[va] = predict_composition(cm, ci, X[va])
    source[va] = "train_only_model(out_of_sample)"
    mean_comp_train = Y[tr].mean(0)
    del cm, ci

    # ---- train+val -> test (and in-sample for train) ----
    tv = tr | va
    valid_cols = X.columns[X[tv].notna().any()].tolist()
    log("EXP038 train+val -> test")
    m = train_hierarchical(X.loc[tv, valid_cols], y[tv], kwargs)
    other = ~va
    pred_dom[other], pred_grp[other] = predict_hierarchical(X.loc[other, valid_cols], m)
    pred_prob[other] = predict_hierarchical_proba(X.loc[other, valid_cols], m)
    importance = pd.DataFrame({"feature": valid_cols, "importance_stage1": m["stage1"].feature_importances_})
    del m
    log("EXP076 train+val -> test")
    cm, ci = fit_composition(X.loc[tv, valid_cols], Y[tv], kwargs)
    pred_comp[other] = predict_composition(cm, ci, X.loc[other, valid_cols])
    imp_comp = np.mean([e.feature_importances_ for e in cm.estimators_], axis=0)
    importance["importance_composition_mean"] = imp_comp
    importance.sort_values("importance_stage1", ascending=False).to_csv(
        args.out_tables / f"{args.prefix}_feature_importance.csv", index=False)
    del cm, ci
    source[te] = "train_val_model(out_of_sample)"
    source[tr] = "train_val_model(in_sample)"
    source[~lab & other] = "train_val_model(unlabelled)"
    log("predictions done")

    # ---- prediction table ----
    out = meta[["id", "subregion", "dataset_split", "pindala", "keskm_vanus", "arengukl_kood", "peapuuliik_kood",
                "label_layer", "has_label", "dominant", "dominant_share", "stand_type", "n_groups_present",
                "n_species_records", "usable_windows"]].copy()
    out["prediction_source"] = source
    out["exp038_pred"] = pred_dom
    out["exp038_group_pred"] = pred_grp
    for i, s in enumerate(SPECIES_7):
        out[f"true_{s}"] = Y[:, i]
        out[f"exp076_pred_{s}"] = pred_comp[:, i].round(3)
        out[f"exp038_prob_{s}"] = pred_prob[:, i].round(5)
    P = pred_comp
    out["exp076_pred_dominant"] = np.where(np.isfinite(P).all(1), np.array(SPECIES_7, dtype=object)[np.nan_to_num(P).argmax(1)], None)
    out["exp076_reassignment_error_pp"] = np.abs(Y - P).sum(1) / 2
    out["exp038_correct"] = out["exp038_pred"] == out["dominant"]
    srt = np.argsort(-np.nan_to_num(Y, nan=-1), axis=1)
    sp = np.array(SPECIES_7, dtype=object)
    second = sp[srt[:, 1]]
    second_share = np.take_along_axis(np.nan_to_num(Y), srt[:, 1:2], 1)[:, 0]
    out["second_species"] = np.where(second_share > 0, second, None)
    out["second_share"] = second_share
    out["exp038_pred_in_top2"] = (out["exp038_pred"] == out["dominant"]) | (
        (out["exp038_pred"] == out["second_species"]) & (out["second_share"] > 0))
    pred_share_of_true = np.full(len(out), np.nan)
    for i, s in enumerate(SPECIES_7):
        msk = (out["exp038_pred"] == s).to_numpy()
        pred_share_of_true[msk] = Y[msk, i]
    out["true_share_of_exp038_pred"] = pred_share_of_true
    out.to_csv(args.out_predictions / f"{args.prefix}_predictions.csv", index=False)
    log("wrote predictions")

    extra = dict(features=len(keep_cols), features_train_val=len(valid_cols), device=args.device,
                 training_seconds=round(time.time() - t0))
    write_metrics(out, args, extra)
    log("done")


def write_metrics(out, args, extra=None):
    """All evaluation tables, computed from the prediction table alone."""
    has = out["has_label"].to_numpy(dtype=bool)
    src = out["prediction_source"]
    va = has & (src == "train_only_model(out_of_sample)").to_numpy()
    te = has & (src == "train_val_model(out_of_sample)").to_numpy()
    tr = has & (src == "train_val_model(in_sample)").to_numpy()
    Y = out[[f"true_{s}" for s in SPECIES_7]].to_numpy(dtype=float)
    P = out[[f"exp076_pred_{s}" for s in SPECIES_7]].to_numpy(dtype=float)
    mean_comp_train = Y[tr].mean(0)
    rows, per_class, comp_rows, cms = [], [], [], {}
    evalsets = {"val": va, "test": te}
    area = out["pindala"].to_numpy(dtype=float)

    def cuts(df):
        yield "all", "all", np.ones(len(df), bool)
        for v in ("single", "mixed"):
            yield "stand_type", v, (df["stand_type"] == v).to_numpy()
        for v in sorted(df["subregion"].dropna().unique()):
            yield "subregion", v, (df["subregion"] == v).to_numpy()
        ds = df["dominant_share"].to_numpy()
        edges = [(0, 40, "<40"), (40, 50, "40-49"), (50, 60, "50-59"), (60, 70, "60-69"),
                 (70, 80, "70-79"), (80, 90, "80-89"), (90, 100, "90-99"), (100, 101, "100")]
        b = np.select([(ds >= lo) & (ds < hi) for lo, hi, _ in edges], [n for _, _, n in edges], "")
        for v in ["<40", "40-49", "50-59", "60-69", "70-79", "80-89", "90-99", "100"]:
            yield "dominant_share_bin", v, (b == v)
        a = pd.cut(df["pindala"], [0, 0.5, 1, 2, 5, np.inf], labels=["<0.5ha", "0.5-1ha", "1-2ha", "2-5ha", ">=5ha"], right=False)
        for v in a.cat.categories:
            yield "area", v, (a == v).to_numpy()
        for v in sorted(df["n_groups_present"].unique()):
            yield "n_species_groups", str(v), (df["n_groups_present"] == v).to_numpy()
        for v in sorted(df["arengukl_kood"].dropna().unique()):
            yield "development_class", v, (df["arengukl_kood"] == v).to_numpy()
        uw = pd.cut(df["usable_windows"], [0, 18, 21, 24, 38], right=False, labels=["<18", "18-20", "21-23", ">=24"])
        for v in uw.cat.categories:
            yield "usable_windows", v, (uw == v).to_numpy()

    for split_name, mask in evalsets.items():
        sub = out[mask]
        Ysub, Psub, asub = Y[mask], P[mask], area[mask]
        for dim, val, mm in cuts(sub):
            if mm.sum() == 0:
                continue
            r = cls_metrics(sub["dominant"][mm], sub["exp038_pred"][mm])
            r.update(split=split_name, dimension=dim, value=val,
                     top2_hit_rate=sub["exp038_pred_in_top2"][mm].mean(),
                     mean_true_share_of_pred=sub["true_share_of_exp038_pred"][mm].mean(),
                     exp076_derived_dominant_accuracy=(sub["exp076_pred_dominant"][mm] == sub["dominant"][mm]).mean())
            rows.append(r)
            c = comp_metrics(Ysub[mm], Psub[mm], asub[mm])
            c.update(split=split_name, dimension=dim, value=val,
                     baseline_mean_train_reassignment_pp=(np.abs(Ysub[mm] - mean_comp_train).sum(1) / 2).mean())
            comp_rows.append(c)
        for st in ("all", "single", "mixed"):
            mm = np.ones(len(sub), bool) if st == "all" else (sub["stand_type"] == st).to_numpy()
            yt, yp = sub["dominant"][mm], sub["exp038_pred"][mm]
            pr, rc, f1, sup = precision_recall_fscore_support(yt, yp, labels=CLASSES, zero_division=0)
            for i, s in enumerate(CLASSES):
                per_class.append(dict(split=split_name, stand_type=st, species=s, precision=pr[i], recall=rc[i],
                                      f1=f1[i], support=sup[i], predicted=int((yp == s).sum())))
            cms[f"{split_name}_{st}"] = pd.DataFrame(confusion_matrix(yt, yp, labels=CLASSES),
                                                     index=[f"true_{s}" for s in CLASSES],
                                                     columns=[f"pred_{s}" for s in CLASSES])
    cls_df = pd.DataFrame(rows)
    cls_df = cls_df[["split", "dimension", "value"] + [c for c in cls_df.columns if c not in ("split", "dimension", "value")]]
    comp_df = pd.DataFrame(comp_rows)
    comp_df = comp_df[["split", "dimension", "value"] + [c for c in comp_df.columns if c not in ("split", "dimension", "value")]]
    pc_df = pd.DataFrame(per_class)
    cls_df.to_csv(args.out_tables / f"{args.prefix}_exp038_metrics.csv", index=False)
    comp_df.to_csv(args.out_tables / f"{args.prefix}_exp076_metrics.csv", index=False)
    pc_df.to_csv(args.out_tables / f"{args.prefix}_exp038_per_species.csv", index=False)
    pd.concat({k: v for k, v in cms.items()}, names=["set", "true"]).to_csv(
        args.out_tables / f"{args.prefix}_exp038_confusion.csv")
    pea = out["peapuuliik_kood"].map(lambda c: species_group(c) if isinstance(c, str) else None)
    info = dict(stands=len(out), labelled=int(has.sum()), train=int(tr.sum()), val=int(va.sum()), test=int(te.sum()),
                label_layer_counts=out["label_layer"].value_counts(dropna=False).to_dict(),
                stand_type_counts={k: int(v) for k, v in out["stand_type"].value_counts().items()},
                dominant_counts_by_split=out[has].groupby(["dataset_split", "dominant"]).size().unstack(fill_value=0).to_dict(),
                mean_composition_train=dict(zip(SPECIES_7, mean_comp_train.round(2).tolist())),
                peapuuliik_agreement=float((out.loc[has, "dominant"] == pea[has]).mean()),
                **(extra or {}))
    (args.out_tables / f"{args.prefix}_run.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(json.dumps(info, indent=2, default=str))


if __name__ == "__main__":
    main()
