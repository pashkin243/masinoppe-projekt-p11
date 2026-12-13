"""Per-stand feature table for the Metsaregister 2022 stands, robust version.

Builds on scripts/prepare_metsaregister_2022_features.py (which is left
unchanged, because the temporal-network scripts hash it) and differs in:

* Species-signature features average a period of 10-day windows instead of
  one window. Single windows are cloudy for many stands: 2025-05-21 has no
  observation for 69 % of stands, 2025-07-20 for 55 %, 2025-02-20 for 49 %.
* Seasonal means for all 14 measurements, not only NDVI, NDMI and NBR.
* April-October max, median and range of NDVI, NDRE and NDMI.
* The number of usable 10-day windows.

The output keeps every column of the original table (raw 10-day means,
elevation, canopy height, soil) under the same names, so models can switch
between the two tables. Writes data/processed/metsaregister_2022_features_v2.parquet.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_metsaregister_2022_features import (  # noqa: E402
    HEIGHT_PATH, ROOT, SENTINEL2_PATH, SOIL_PATH, TS_FEATURE_COLS, WINDOWS, encode_aux, load_features,
    read_aux_table)

SEASONS = {"winter": (12, 1, 2), "spring": (3, 4, 5), "summer": (6, 7, 8), "autumn": (9, 10, 11)}


def _cols(feature, start, end):
    return [f"{feature}_{w.replace('-', '_')}" for w in WINDOWS if start <= w[5:] <= end]


def period_mean(df, feature, start, end):
    """Mean of one measurement over the windows starting between start and end (MM-DD)."""
    return df.reindex(columns=_cols(feature, start, end)).mean(axis=1)


def mean_of(*series):
    return pd.concat(series, axis=1).mean(axis=1)


def signature_features(df):
    p = lambda f, a, b: period_mean(df, f, a, b)
    h = df.reindex(columns=["height_max", "height_std", "height_mean"])
    early = {f: p(f"{f}_mean", "09-01", "09-20") for f in ("NDVI", "NDRE", "NDMI", "NBR")}
    late = {f: p(f"{f}_mean", "09-21", "10-31") for f in ("NDVI", "NDRE", "NDMI", "NBR", "B11", "B8", "B7")}
    feb = {f: p(f"{f}_mean", "02-01", "02-28") for f in ("B11", "B12", "NDVI")}
    july = {f: p(f"{f}_mean", "07-01", "07-31") for f in ("B6", "B7", "B8", "B8A", "B11", "B12", "NDVI")}
    may = {f: p(f"{f}_mean", "04-21", "05-20") for f in ("B8", "B8A", "B6", "NDVI")}
    spring = p("NDVI_mean", "04-01", "05-10")
    green = p("NDVI_mean", "05-11", "06-30")
    f = {
        "canopy_max_plus_sd_m": h["height_max"] + h["height_std"],
        "canopy_max_times_sd_m2": h["height_max"] * h["height_std"],
        "canopy_structure_ratio": h["height_std"] / (h["height_mean"] + 1),
        "HB_autumn_ndre": late["NDRE"],
        "KS_moisture_index": mean_of(late["NDMI"], late["NDRE"]),
        "KS_autumn_swir": late["B11"],
        "KU_winter_index": mean_of(feb["B11"], feb["B12"], feb["NDVI"]),
        "KU_autumn_index": mean_of(late["NDRE"], late["NDVI"], late["NDMI"]),
        "LM_autumn_index": mean_of(late["NDRE"], late["NDVI"], late["B8"], late["B7"]),
        "LV_july_index": mean_of(july["B6"], july["B7"], july["B8"], july["B8A"]),
        "LV_july_swir_index": mean_of(july["B11"], july["B12"]),
        "MA_spring_nir": mean_of(may["B8"], may["B8A"], may["B6"], may["NDVI"]),
        "NDVI_change_spring": green - spring,
        "NDVI_change_summer": july["NDVI"] - green,
    }
    for k in ("NDVI", "NDRE", "NDMI", "NBR"):
        f[f"{k}_change_autumn"] = late[k] - early[k]
    for k in ("NDVI", "NDRE", "NDMI"):
        v = df.reindex(columns=_cols(f"{k}_mean", "04-01", "10-31"))
        f[f"{k}_season_max"] = v.max(axis=1)
        f[f"{k}_season_median"] = v.median(axis=1)
        f[f"{k}_season_range"] = v.max(axis=1) - v.min(axis=1)
    return pd.DataFrame(f, index=df.index, dtype="float32")


def seasonal_means(df):
    out = {}
    for season, months in SEASONS.items():
        dates = [w.replace("-", "_") for w in WINDOWS if int(w[5:7]) in months]
        for feature in TS_FEATURE_COLS:
            name = feature.removesuffix("_mean")
            out[f"{name}_{season}_mean"] = df.reindex(columns=[f"{feature}_{d}" for d in dates]).mean(axis=1)
    return pd.DataFrame(out, index=df.index, dtype="float32")


def build(sentinel2_path, height_path, soil_path):
    height, soil = read_aux_table(height_path), read_aux_table(soil_path)
    ids = height.index.union(soil.index).sort_values()
    aux = encode_aux(height, soil, ids)
    s2, usable = load_features(sentinel2_path, ids)
    base = pd.concat([s2, aux], axis=1)
    table = pd.concat([base, signature_features(base), seasonal_means(s2)], axis=1)
    table["usable_windows"] = usable.astype("float32")
    table.insert(0, "id", ids.to_numpy())
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sentinel2", type=Path, default=SENTINEL2_PATH)
    ap.add_argument("--height", type=Path, default=HEIGHT_PATH)
    ap.add_argument("--soil", type=Path, default=SOIL_PATH)
    ap.add_argument("--output", type=Path, default=ROOT / "data/processed/metsaregister_2022_features_v2.parquet")
    args = ap.parse_args()
    table = build(args.sentinel2, args.height, args.soil)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.output, index=False, compression="zstd")
    derived = [c for c in table.columns if not c[-10:].replace("_", "").isdigit()]
    print(f"wrote {args.output}: {len(table):,} stands, {table.shape[1] - 1} features")
    miss = table[derived].isna().mean().mul(100).round(2).sort_values(ascending=False)
    print("missing % of the non-window features (top 15):")
    print(miss.head(15).to_string())


if __name__ == "__main__":
    main()
