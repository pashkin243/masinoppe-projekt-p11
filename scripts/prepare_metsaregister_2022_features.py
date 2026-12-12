"""Build per-stand Metsaregister 2022 features without training a model."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
INTERMEDIATE = ROOT / "data/intermediate"
SENTINEL2_PATH = INTERMEDIATE / "metsaregister_2022_sentinel2_split.parquet"
HEIGHT_PATH = INTERMEDIATE / "metsaregister_2022_stand_height_features.parquet"
SOIL_PATH = INTERMEDIATE / "metsaregister_2022_stand_soil_features.parquet"

TS_FEATURE_COLS = ["B2_mean", "B3_mean", "B4_mean", "B5_mean", "B6_mean", "B7_mean", "B8_mean",
                   "B8A_mean", "B11_mean", "B12_mean", "NDVI_mean", "NDRE_mean", "NDMI_mean", "NBR_mean"]


WINDOWS = pd.date_range("2025-01-01", "2025-12-31", freq="10D", inclusive="left")
WINDOWS = WINDOWS.strftime("%Y-%m-%d").tolist()


def safe_mean(df, cols):
    existing = [c for c in cols if c in df.columns]
    return df[existing].mean(axis=1) if existing else np.nan


def safe_diff(df, late, early):
    return df[late] - df[early] if late in df.columns and early in df.columns else np.nan


def seasonal_means(sentinel2):
    """Average each index by the month in which its 10-day window starts."""
    seasons = {
        "spring": (3, 4, 5),
        "summer": (6, 7, 8),
        "autumn": (9, 10, 11),
        "winter": (12, 1, 2),
    }
    averages = {}
    for season, months in seasons.items():
        dates = [window.replace("-", "_") for window in WINDOWS if int(window[5:7]) in months]
        for index in ("NDVI", "NDMI", "NBR"):
            columns = [f"{index}_mean_{day}" for day in dates]
            averages[f"{index}_{season}_mean"] = sentinel2.reindex(columns=columns).mean(axis=1)
    return pd.DataFrame(averages, index=sentinel2.index, dtype="float32")


def add_species_signature_features(df):
    # Missing canopy measurements remain NaN.
    height = df.reindex(columns=["height_max", "height_std", "height_mean"])
    features = {
        "canopy_max_plus_sd_m": height["height_max"] + height["height_std"],
        "canopy_max_times_sd_m2": height["height_max"] * height["height_std"],
        "canopy_structure_ratio": height["height_std"] / (height["height_mean"] + 1),
    }
    features["HB_autumn_ndre"] = safe_mean(df, ["NDRE_mean_2025_09_28", "NDRE_mean_2025_10_08", "NDRE_mean_2025_10_18"])
    features["KS_moisture_index"] = safe_mean(df, ["NDMI_mean_2025_09_28", "NDRE_mean_2025_09_28", "B11_mean_2025_09_28"])
    features["KU_winter_index"] = safe_mean(df, ["B11_mean_2025_02_20", "B12_mean_2025_02_20", "NDVI_mean_2025_02_20"])
    features["KU_autumn_index"] = safe_mean(df, ["NDRE_mean_2025_09_28", "NDVI_mean_2025_10_18", "NDMI_mean_2025_09_28"])
    features["LM_autumn_index"] = safe_mean(df, ["NDRE_mean_2025_09_28", "NDVI_mean_2025_09_28", "B8_mean_2025_09_28", "B7_mean_2025_09_28"])
    features["LV_july_index"] = safe_mean(df, ["B6_mean_2025_07_20", "B7_mean_2025_07_20", "B8_mean_2025_07_20", "B8A_mean_2025_07_20"])
    features["LV_july_swir_index"] = safe_mean(df, ["B11_mean_2025_07_20", "B12_mean_2025_07_20"])
    features["MA_spring_nir"] = safe_mean(df, ["B8_mean_2025_05_01", "B8A_mean_2025_05_01", "B6_mean_2025_05_01", "NDVI_mean_2025_05_01"])
    features["NDVI_change_spring"] = safe_diff(df, "NDVI_mean_2025_05_21", "NDVI_mean_2025_04_11")
    features["NDVI_change_summer"] = safe_diff(df, "NDVI_mean_2025_07_20", "NDVI_mean_2025_05_21")
    features["NDVI_change_autumn"] = safe_diff(df, "NDVI_mean_2025_10_18", "NDVI_mean_2025_09_08")
    features["NDRE_change_autumn"] = safe_diff(df, "NDRE_mean_2025_10_18", "NDRE_mean_2025_09_08")
    features["NDMI_change_autumn"] = safe_diff(df, "NDMI_mean_2025_10_18", "NDMI_mean_2025_09_08")
    features["NBR_change_autumn"] = safe_diff(df, "NBR_mean_2025_10_18", "NBR_mean_2025_09_08")
    derived = pd.DataFrame(features, index=df.index, dtype="float32")
    return pd.concat([df, derived], axis=1)


def load_features(parquet, stand_ids):
    cols = ["id", "date_from"] + TS_FEATURE_COLS
    stand_index = pd.Index(stand_ids)
    window_index = {window: i for i, window in enumerate(WINDOWS)}
    arr = np.full((len(stand_ids), len(WINDOWS), len(TS_FEATURE_COLS)), np.nan, dtype=np.float32)
    for batch in pq.ParquetFile(parquet).iter_batches(columns=cols):
        frame = batch.to_pandas()
        ids = pd.to_numeric(frame["id"], errors="raise").astype(np.int64)
        win = frame["date_from"].astype("string").str[:10].map(window_index)
        pos = stand_index.get_indexer(ids)
        keep = (pos >= 0) & win.notna().to_numpy()
        values = frame.loc[keep, TS_FEATURE_COLS].to_numpy(dtype=np.float32, copy=True)
        values[~np.isfinite(values)] = np.nan
        arr[pos[keep], win[keep].to_numpy(dtype=int)] = values
    names = [f"{f}_{w.replace('-', '_')}" for w in WINDOWS for f in TS_FEATURE_COLS]
    df = pd.DataFrame(arr.reshape(len(stand_ids), -1), columns=names)
    usable_windows = np.isfinite(arr[:, :, 0]).sum(1)
    return df, usable_windows


AUX_HEIGHT_MAP = {  # EXP038 auxiliary names <- 2022 canopy-height columns (nDSM 2020-2023)
    "canopy_mean_m": "height_mean", "canopy_p50_m": "height_median", "canopy_sd_m": "height_std",
    "canopy_max_m": "height_max",
}
AUX_EXTRA_NUMERIC = ["canopy_p90_m", "canopy_cover_2m_pct", "elevation_mean_m", "elevation_sd_m",
                     "soil_coverage_pct", "sand1", "silt1", "clay1", "soc1"]


def read_aux_table(path):
    if Path(path).suffix == ".csv":
        table = pd.read_csv(path, dtype={"id": "int64"})
    else:
        table = pd.read_parquet(path)
    table["id"] = pd.to_numeric(table["id"], errors="raise").astype(np.int64)
    table = table.set_index("id")
    if not table.index.is_unique:
        raise ValueError(f"{path} contains duplicate stand IDs")
    return table


def encode_aux(height, soil, stand_ids):
    joined = height.join(soil, how="outer").reindex(stand_ids)
    numeric = joined[list(AUX_HEIGHT_MAP) + AUX_EXTRA_NUMERIC]
    numeric = numeric.rename(columns=AUX_HEIGHT_MAP).astype("float32")
    soil_type = joined["dominant_soil_type"].fillna("MISSING").astype(str)
    categories = pd.get_dummies(soil_type, prefix="soil_type", dtype="float32")
    return pd.concat([numeric, categories], axis=1).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height", type=Path, default=HEIGHT_PATH)
    parser.add_argument("--soil", type=Path, default=SOIL_PATH)
    parser.add_argument("--sentinel2", type=Path, default=SENTINEL2_PATH,
                        help="Path to the required merged Sentinel-2 Parquet.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / "data/processed/metsaregister_2022_features.parquet"
    sources = [args.sentinel2, args.height, args.soil]
    if output.resolve() in {path.resolve() for path in sources}:
        parser.error("--output must differ from the input files")
    for path in sources:
        if not path.is_file():
            parser.error(f"Input file not found: {path}")

    height = read_aux_table(args.height)
    soil = read_aux_table(args.soil)
    ids = height.index.union(soil.index).sort_values()
    auxiliary = encode_aux(height, soil, ids)
    sentinel2, usable = load_features(args.sentinel2, ids)
    if not usable.any():
        parser.error("No usable Sentinel-2 windows matched the auxiliary stand IDs")
    print(f"Stands with usable Sentinel-2 windows: {np.count_nonzero(usable):,}/{len(ids):,}")
    features = add_species_signature_features(pd.concat([sentinel2, auxiliary], axis=1))
    features = pd.concat([features, seasonal_means(sentinel2)], axis=1)
    features.insert(0, "id", ids)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        features.to_parquet(staged, index=False)
        staged.replace(output)
    print(f"Saved {len(features):,} stands and {features.shape[1] - 1} features to {output}")


if __name__ == "__main__":
    main()
