"""Elevation, canopy height and soil features for every Metsaregister 2022 stand.

Uses the same definitions as the team's scripts for the original 86k-stand
sample (``prepare_height_features.py`` and ``prepare_soil_features.py``):

* Elevation: mean and standard deviation of the 10 m DTM pixels whose centres
  fall inside the stand.
* Soil: EstSoil-EH v1.2c polygons intersected with the stand. Dominant soil
  type by overlap area, soil-map coverage and area-weighted ``sand1``,
  ``silt1``, ``clay1`` and ``soc1``.

Added: canopy height from the Maa- ja Ruumiamet nDSM 2020-2023 (5 m, 1 km
tiles named ``<northing km - 6000><easting km>_ndsm_5m.tif``). Pixels with centres
inside the stand give mean, standard deviation, median, 90th percentile,
maximum and the share of pixels at least 2 m high. The nDSM stores heights
below 2 m as 0, so 0 is a valid value. ``canopy_coverage_pct`` is the share
of the stand's pixels that fall on a tile; stands outside the tiles get NaN.

Raster statistics are computed per 10 km block of stands in parallel. Results
are identical to per-stand window reads because the pixel grid is the same.

Outputs (Parquet, one row per stand):
    data/intermediate/metsaregister_2022_stand_height_features.parquet
    data/intermediate/metsaregister_2022_stand_soil_features.parquet
Documentation and validation: analysis/metsaregister_2022/aux_features.md

Run:
    python scripts/prepare_stand_aux_features_2022.py            # all steps
    python scripts/prepare_stand_aux_features_2022.py --steps soil
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.windows import Window, from_bounds

TREESPECIES = Path(r"C:\Users\ADMIN\Documents\GitHub\TreeSpecies")
REPO = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "stands": TREESPECIES / "data/processed/Metsaregister_2022_valid_unique.gpkg",
    "dtm": TREESPECIES / "data/external/height/DTM_10m_eesti.tif",
    "ndsm_dir": TREESPECIES / "data/external/canopy_height",
    "soil": TREESPECIES / "data/external/EstSoil-EH_v1.2c.shp/EstSoil-EH_v1.2c.shp",
    "height_out": REPO / "data/intermediate/metsaregister_2022_stand_height_features.parquet",
    "soil_out": REPO / "data/intermediate/metsaregister_2022_stand_soil_features.parquet",
}

SOIL_TYPE = "est_soilty"
SOIL_FIELDS = ["sand1", "silt1", "clay1", "soc1"]
SOIL_BATCH = 2_000
BLOCK_M = 10_000
TILE_M = 1_000
NDSM_RES = 5.0
CANOPY_MIN_M = 2.0

ELEV_COLS = ["elevation_mean_m", "elevation_sd_m"]
CANOPY_COLS = [
    "canopy_mean_m", "canopy_sd_m", "canopy_p50_m", "canopy_p90_m", "canopy_max_m",
    "canopy_cover_2m_pct", "canopy_pixels", "canopy_coverage_pct",
]


def log(t0: float, msg: str) -> None:
    print(f"[{time.time() - t0:8.0f}s] {msg}", flush=True)


def load_stands(path: Path) -> gpd.GeoDataFrame:
    stands = gpd.read_file(path, columns=["id"])
    stands = stands[["id", "geometry"]].to_crs(3301)
    ids = pd.to_numeric(stands["id"], errors="raise")
    if ids.isna().any() or not ids.is_unique or not ids.eq(ids.round()).all():
        raise ValueError("Expected one polygon per stand with an integer-valued ID.")
    stands["id"] = ids.astype("int64").astype(str)
    if stands.geometry.is_empty.any() or stands.geometry.isna().any():
        raise ValueError("Empty stand geometry found.")
    return stands


# ---------------------------------------------------------------- rasters
def _read_ndsm(ndsm_dir: str, left: float, bottom: float, right: float, top: float):
    """Mosaic the 1 km nDSM tiles covering the bounds (snapped to 5 m)."""
    left = np.floor(left / NDSM_RES) * NDSM_RES
    bottom = np.floor(bottom / NDSM_RES) * NDSM_RES
    right = np.ceil(right / NDSM_RES) * NDSM_RES
    top = np.ceil(top / NDSM_RES) * NDSM_RES
    width = int(round((right - left) / NDSM_RES))
    height = int(round((top - bottom) / NDSM_RES))
    out = np.full((height, width), np.nan, dtype=np.float32)
    transform = from_origin(left, top, NDSM_RES, NDSM_RES)
    for ty in range(int(bottom // TILE_M), int(np.ceil(top / TILE_M))):
        for tx in range(int(left // TILE_M), int(np.ceil(right / TILE_M))):
            # Tile names drop the leading "6" of the northing: 377650 = N 6377 km, E 650 km.
            path = os.path.join(ndsm_dir, f"{ty - 6000}{tx}_ndsm_5m.tif")
            if not os.path.exists(path):
                continue
            with rasterio.open(path) as src:
                b = src.bounds
                il, ib = max(b.left, left), max(b.bottom, bottom)
                ir, it = min(b.right, right), min(b.top, top)
                if il >= ir or ib >= it:
                    continue
                win = from_bounds(il, ib, ir, it, src.transform).round_offsets().round_lengths()
                data = src.read(1, window=win).astype(np.float32)
                if src.nodata is not None:
                    data[data == src.nodata] = np.nan
                r0 = int(round((top - it) / NDSM_RES))
                c0 = int(round((il - left) / NDSM_RES))
                out[r0:r0 + data.shape[0], c0:c0 + data.shape[1]] = data
    return out, transform


def _pixels(array, transform, geom):
    """Values of pixels whose centres lie inside geom (rasterio default)."""
    inv = ~transform
    minx, miny, maxx, maxy = geom.bounds
    c0, r0 = inv * (minx, maxy)
    c1, r1 = inv * (maxx, miny)
    r0, c0 = max(int(np.floor(r0)), 0), max(int(np.floor(c0)), 0)
    r1, c1 = min(int(np.ceil(r1)), array.shape[0]), min(int(np.ceil(c1)), array.shape[1])
    if r1 <= r0 or c1 <= c0:
        return array[:0, :0].ravel()
    sub = array[r0:r1, c0:c1]
    sub_transform = transform * transform.translation(c0, r0)
    inside = geometry_mask([geom], sub.shape, sub_transform, invert=True)
    return sub[inside]


def raster_block(args):
    ids, wkbs, dtm_path, ndsm_dir = args
    geoms = gpd.GeoSeries.from_wkb(wkbs, crs=3301)
    left, bottom, right, top = geoms.total_bounds
    rows = []
    with rasterio.open(dtm_path) as dtm:
        win = from_bounds(left, bottom, right, top, dtm.transform)
        win = win.round_offsets(op="floor").round_lengths(op="ceil")
        win = Window(win.col_off, win.row_off, win.width + 1, win.height + 1)
        elev = dtm.read(1, window=win, boundless=True, masked=True).astype(np.float64)
        elev = elev.filled(np.nan)
        elev_transform = dtm.window_transform(win)
    canopy, canopy_transform = _read_ndsm(ndsm_dir, left, bottom, right, top)
    for sid, geom in zip(ids, geoms):
        e = _pixels(elev, elev_transform, geom)
        e = e[np.isfinite(e)]
        row = [sid,
               e.mean() if e.size else np.nan,
               e.std() if e.size else np.nan]
        c_all = _pixels(canopy, canopy_transform, geom)
        c = c_all[np.isfinite(c_all)].astype(np.float64)
        if c.size:
            row += [c.mean(), c.std(), np.percentile(c, 50), np.percentile(c, 90), c.max(),
                    100.0 * (c >= CANOPY_MIN_M).mean(), c.size, 100.0 * c.size / c_all.size]
        else:
            row += [np.nan] * 5 + [np.nan, 0, 0.0 if c_all.size else np.nan]
        rows.append(row)
    return rows


def run_rasters(stands, dtm, ndsm_dir, out, workers, t0):
    tiles = sum(1 for n in os.listdir(ndsm_dir) if n.endswith("_ndsm_5m.tif"))
    log(t0, f"nDSM tiles: {tiles:,}")
    rp = stands.geometry.representative_point()
    key = (rp.x // BLOCK_M).astype(int).astype(str) + "_" + (rp.y // BLOCK_M).astype(int).astype(str)
    tasks = [
        (g["id"].tolist(), g.geometry.to_wkb().tolist(), str(dtm), str(ndsm_dir))
        for _, g in stands.groupby(key.to_numpy(), sort=True)
    ]
    log(t0, f"raster blocks: {len(tasks):,} for {len(stands):,} stands, {workers} workers")
    rows, done = [], 0
    with ProcessPoolExecutor(workers) as pool:
        for res in pool.map(raster_block, tasks, chunksize=1):
            rows.extend(res)
            done += 1
            if done % 100 == 0 or done == len(tasks):
                log(t0, f"  blocks {done:,}/{len(tasks):,}, stands {len(rows):,}")
    df = pd.DataFrame(rows, columns=["id", *ELEV_COLS, *CANOPY_COLS])
    df["canopy_pixels"] = df["canopy_pixels"].astype("Int64")
    df = df.set_index("id").loc[stands["id"]].reset_index()
    write_table(df, out)
    log(t0, f"wrote {out} ({len(df):,} rows)")
    return df


# ------------------------------------------------------------------- soil
def run_soil(stands, soil_path, out, t0):
    soil = gpd.read_file(soil_path, columns=[SOIL_TYPE, *SOIL_FIELDS]).to_crs(stands.crs)
    log(t0, f"soil polygons: {len(soil):,}")
    soil.sindex
    order = stands.geometry.hilbert_distance().sort_values().index
    stands = stands.loc[order]
    results = []
    n_batches = int(np.ceil(len(stands) / SOIL_BATCH))
    for b, start in enumerate(range(0, len(stands), SOIL_BATCH), 1):
        batch = stands.iloc[start:start + SOIL_BATCH]
        stand_area = batch.set_index("id").geometry.area
        if not stand_area.gt(0).all():
            raise ValueError("Every stand must have a positive area.")
        idx = np.unique(soil.sindex.query(batch.geometry, predicate="intersects")[1])
        candidates = soil.iloc[idx]
        intersection = gpd.overlay(batch, candidates, how="intersection", keep_geom_type=True)
        intersection["overlap_m2"] = intersection.geometry.area
        intersection = intersection.loc[intersection["overlap_m2"] > 0]

        area_by_type = intersection.groupby(["id", SOIL_TYPE], as_index=False)["overlap_m2"].sum()
        dominant = (
            area_by_type.sort_values(["overlap_m2", SOIL_TYPE], ascending=[False, True])
            .drop_duplicates(subset="id")
            .set_index("id")[SOIL_TYPE]
            .rename("dominant_soil_type")
        )
        covered = intersection.groupby("id")["overlap_m2"].sum()
        coverage = 100 * covered.reindex(stand_area.index, fill_value=0) / stand_area
        if not coverage.between(0, 100 + 1e-6).all():
            raise ValueError("Soil coverage exceeds the stand area. Check for overlapping soil polygons.")
        features = coverage.clip(upper=100).rename("soil_coverage_pct").to_frame().join(dominant)
        for field in SOIL_FIELDS:
            valid = intersection.loc[intersection[field].notna()]
            weights = valid.groupby("id")["overlap_m2"].sum()
            weighted = (valid[field] * valid["overlap_m2"]).groupby(valid["id"]).sum()
            features[field] = weighted / weights
        results.append(features)
        if b % 25 == 0 or b == n_batches:
            log(t0, f"  soil batches {b:,}/{n_batches:,}")

    df = pd.concat(results)
    df.index.name = "id"
    df = df.reset_index()[["id", "dominant_soil_type", "soil_coverage_pct", *SOIL_FIELDS]]
    write_table(df, out)
    log(t0, f"wrote {out} ({len(df):,} rows)")
    return df


def write_table(df: pd.DataFrame, out: Path) -> None:
    """Parquet (zstd) by default; CSV when the output path ends in .csv."""
    df = df.copy()
    df["id"] = df["id"].astype("int64")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".csv":
        df.to_csv(out, index=False)
    else:
        df.to_parquet(out, compression="zstd", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=Path, default=v)
    ap.add_argument("--steps", nargs="+", choices=["rasters", "soil"], default=["rasters", "soil"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=None, help="Use only the first N stands (testing).")
    args = ap.parse_args()

    t0 = time.time()
    stands = load_stands(args.stands)
    if args.limit:
        stands = stands.iloc[:args.limit].copy()
    log(t0, f"stands: {len(stands):,}")
    if "rasters" in args.steps:
        run_rasters(stands, args.dtm, args.ndsm_dir, args.height_out, args.workers, t0)
    if "soil" in args.steps:
        run_soil(stands, args.soil, args.soil_out, t0)
    log(t0, "done")


if __name__ == "__main__":
    main()
