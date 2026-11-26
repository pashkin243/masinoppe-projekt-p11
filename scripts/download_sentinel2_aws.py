"""Download 2025 Sentinel-2 statistics from AWS with shared reads and checkpoints.

Example from the repo root (one line):
python scripts/download_sentinel2_aws.py --gpkg data/processed/final_split_clean.gpkg --coverage-file data/intermediate/sentinel2_10day_timeseries_coverage.csv --year 2025 --next 40000 --workers 6 --output-dir aws_fast_2025_next

Use --next large enough that there are at least as many groups as workers.

Speed design:
* One group = all selected stands in one ``--cell-metres`` cell (default 20 km),
  so every scene window is downloaded once per cell (``--group-size`` can still
  cap a group). Image files are read in whole ~10 km blocks, so large cells
  waste far less download than small ones.
* The 11 band files of a scene are read in parallel threads.
* Remote-read GDAL options (HTTP/2 multiplexing, merged ranges, header caching)
  are set for the main process and every worker.
* Per stand, the 10 m grid, the polygon mask and source-pixel lookups are
  computed once and reused for every window and scene (nearest-neighbour
  lookup replaces per-stand ``reproject``; ``--legacy-reproject`` restores the
  old path for comparison runs).
* Each worker receives only the catalogue scenes that touch its group.

Output columns, window boundaries and the coverage format are unchanged.
"""

import os

# Must be set before GDAL is initialised; inherited by worker processes and threads.
for _key, _value in {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_VERSION": "2",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_INGESTED_BYTES_AT_OPEN": "32768",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "100000000",
    "CPL_VSIL_CURL_CACHE_SIZE": "200000000",
    "GDAL_HTTP_TIMEOUT": "60",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_HTTP_RETRY_CODES": "429,500,502,503,504",
}.items():
    os.environ.setdefault(_key, _value)

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import traceback
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.transform import Affine, from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds as window_from_bounds
from shapely.geometry import box, mapping, shape as shapely_shape


ASSETS = {
    "B2": "blue", "B3": "green", "B4": "red", "B5": "rededge1",
    "B6": "rededge2", "B7": "rededge3", "B8": "nir", "B8A": "nir08",
    "B11": "swir16", "B12": "swir22", "SCL": "scl",
}


NAMES = list(ASSETS)[:-1] + ["NDVI", "NDRE", "NDMI", "NBR", "EVI", "CIRE"]


COLUMNS = ["id", "date_from", "date_to"] + [f"{name}_{stat}" for name in NAMES for stat in ("mean", "median")] + ["target", "split", "subregion"]


STAC_SEARCH = "https://earth-search.aws.element84.com/v1/search"
WORK_CRS = "EPSG:32635"
ASSET_THREADS = len(ASSETS)
READ_ATTEMPTS = 5


def utc_date(value):
    day = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return day.strftime("%Y-%m-%dT%H:%M:%SZ")


def load_coverage(path):
    """Read the team's inclusive coverage ranges without changing their file."""
    if path is None:
        return [], {}
    if not path.is_file():
        raise ValueError(f"Coverage file missing: {path}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "covered_from", "covered_to"]:
            raise ValueError("Coverage file must have id,covered_from,covered_to columns")
        rows = list(reader)
    intervals = {}
    for row in rows:
        try:
            key = float(row["id"])
            low = datetime.strptime(row["covered_from"], "%Y-%m-%d").date()
            high = datetime.strptime(row["covered_to"], "%Y-%m-%d").date()
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid coverage row: {row}") from exc
        if low > high or not math.isfinite(key):
            raise ValueError(f"Invalid coverage row: {row}")
        intervals.setdefault(key, []).append((low, high))
    return rows, intervals


def is_covered(intervals, stand_id, start, end):
    """A window is covered only if recorded ranges span it without gaps."""
    wanted_start = datetime.strptime(start, "%Y-%m-%d").date()
    wanted_end = datetime.strptime(end, "%Y-%m-%d").date()
    reach = None
    for low, high in sorted(intervals.get(float(stand_id), [])):
        if reach is None:
            if low > wanted_start:
                return False
            if high >= wanted_start:
                reach = high
        elif low <= reach:
            reach = max(reach, high)
        else:
            break
        if reach is not None and reach >= wanted_end:
            return True
    return False


def search_scenes(geometry, start, end):
    geographic = gpd.GeoSeries([geometry], crs=WORK_CRS).to_crs("EPSG:4326").iloc[0]
    body = {
        "collections": ["sentinel-2-c1-l2a"],
        "intersects": mapping(geographic),
        "datetime": f"{start}/{end}",
        "query": {"eo:cloud_cover": {"lte": 30}},
        "limit": 100,
    }
    items = {}
    url, method = STAC_SEARCH, "POST"
    for _ in range(50):
        response = requests.request(method, url, json=body if method == "POST" else None, timeout=90)
        response.raise_for_status()
        page = response.json()
        items.update({item["id"]: item for item in page["features"]})
        next_link = next((link for link in page.get("links", []) if link["rel"] == "next"), None)
        if next_link is None:
            break
        url = next_link["href"]
        method = next_link.get("method", "GET").upper()
        body = {**body, **next_link.get("body", {})} if next_link.get("merge") else next_link.get("body", {})
    else:
        raise RuntimeError("Catalogue returned more than 50 pages; no partial output written")
    # STAC interval search includes its end; the existing table uses half-open windows.
    return sorted(
        (item for item in items.values() if start <= item["properties"]["datetime"] < end),
        key=lambda item: (item["properties"]["datetime"], item["id"]),
        reverse=True,
    )


def slim_scene(scene):
    """Keep only what workers need, so jobs pickle quickly."""
    return {
        "id": scene["id"],
        "properties": {"datetime": scene["properties"]["datetime"]},
        "geometry": scene["geometry"],
        "assets": {
            asset: {"href": scene["assets"][asset]["href"],
                    "raster:bands": [scene["assets"][asset]["raster:bands"][0]]}
            for asset in ASSETS.values()
        },
    }


def grid_and_mask(geometry):
    left, bottom, right, top = geometry.bounds
    width = max(1, math.floor((right - left) / 10 + 0.5))
    height = max(1, math.floor((top - bottom) / 10 + 0.5))
    grid = from_bounds(left, bottom, right, top, width, height)
    # Empirical edge rule: keep a cell if any of its 8x8 subcell centres is inside.
    fine = geometry_mask(
        [geometry], out_shape=(height * 8, width * 8),
        transform=grid * Affine.scale(1 / 8), invert=True,
    )
    inside = fine.reshape(height, 8, width, 8).any(axis=(1, 3))
    return grid, inside


_TRANSFORMERS = {}


def _transformer(target_crs):
    if target_crs not in _TRANSFORMERS:
        _TRANSFORMERS[target_crs] = Transformer.from_crs(WORK_CRS, target_crs, always_xy=True)
    return _TRANSFORMERS[target_crs]


class Stand:
    """Per-stand geometry work done once and reused for every window and scene."""

    def __init__(self, ident, geometry, target, dataset_split, subregion):
        self.ident = ident
        self.geometry = geometry
        self.target = target
        self.dataset_split = dataset_split
        self.subregion = subregion
        self.grid, self.inside = grid_and_mask(geometry)
        self.shape = self.inside.shape
        rows, cols = np.nonzero(self.inside)
        # Centres of the polygon's 10 m cells in WORK_CRS.
        self.cell_x, self.cell_y = self.grid * (cols + 0.5, rows + 0.5)
        self.cell_x = np.asarray(self.cell_x, dtype=np.float64)
        self.cell_y = np.asarray(self.cell_y, dtype=np.float64)
        self.geographic = gpd.GeoSeries([geometry], crs=WORK_CRS).to_crs("EPSG:4326").iloc[0]
        self._lookups = {}

    def lookup(self, crs, transform, shape):
        """Source (row, col) of each polygon cell, matching GDAL nearest-neighbour warping."""
        key = (crs, tuple(transform)[:6], shape)
        if key not in self._lookups:
            x, y = self.cell_x, self.cell_y
            if crs != WORK_CRS:
                x, y = _transformer(crs).transform(x, y)
            col, row = ~transform * (np.asarray(x), np.asarray(y))
            row = np.floor(np.asarray(row) + 1e-10).astype(np.int64)
            col = np.floor(np.asarray(col) + 1e-10).astype(np.int64)
            ok = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
            self._lookups[key] = (np.where(ok, row, 0), np.where(ok, col, 0), ok)
        return self._lookups[key]


def calculate(stand, start, end, scenes, scene_reader):
    """Most-recent-first mosaic over the stand's 10 m cells, then masked statistics."""
    scenes = [scene for scene in scenes if scene["shape"].intersects(stand.geographic)]
    cells = stand.cell_x.size
    mosaic = {name: np.zeros(cells, dtype=np.float64) for name in ASSETS}
    filled = np.zeros(cells, dtype=bool)
    used = []
    for scene in scenes:
        data, source_valid = scene_reader(scene, stand)
        take = source_valid & ~filled
        for name in ASSETS:
            mosaic[name][take] = data[name][take]
        filled |= take
        used.append(scene["id"])
        if filled.all():
            break
    valid = filled & np.isin(mosaic.pop("SCL"), (4, 5, 6))
    blue, red, rededge, nir, swir1, swir2 = (mosaic[name] for name in ("B2", "B4", "B5", "B8", "B11", "B12"))
    features = dict(mosaic)
    with np.errstate(divide="ignore", invalid="ignore"):
        features.update({
            "NDVI": (nir - red) / (nir + red + 1e-6),
            "NDRE": (nir - rededge) / (nir + rededge + 1e-6),
            "NDMI": (nir - swir1) / (nir + swir1 + 1e-6),
            "NBR": (nir - swir2) / (nir + swir2 + 1e-6),
            "EVI": 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + 1e-6),
            "CIRE": nir / (rededge + 1e-6) - 1,
        })
    row = {"id": stand.ident, "date_from": start, "date_to": end,
           "target": stand.target, "split": stand.dataset_split, "subregion": stand.subregion}
    for name in NAMES:
        values = features[name].astype("float32")[valid]
        row[f"{name}_mean"] = float(np.mean(values, dtype="float64")) if len(values) else None
        row[f"{name}_median"] = float(np.median(values)) if len(values) else None
    audit = {"id": str(stand.ident), "grid_width": stand.shape[1], "grid_height": stand.shape[0],
             "polygon_cells": int(cells), "valid_pixels": int(valid.sum()),
             "candidate_scenes": len(scenes), "used_scenes": used}
    return row, audit


def windows_for(year):
    start, end = date(year, 1, 1), date(year, 12, 31)
    while start < end:
        next_end = min(start + timedelta(days=10), end)
        yield start.isoformat(), next_end.isoformat()
        start = next_end


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path, columns, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def read_padded(source, window):
    """Read a window, filling the part outside the raster with 0 (no boundless VRT)."""
    out = np.zeros((int(window.height), int(window.width)), dtype=source.dtypes[0])
    row0 = max(0, window.row_off)
    col0 = max(0, window.col_off)
    row1 = min(source.height, window.row_off + window.height)
    col1 = min(source.width, window.col_off + window.width)
    if row1 > row0 and col1 > col0:
        inner = Window(col0, row0, col1 - col0, row1 - row0)
        out[row0 - window.row_off:row1 - window.row_off,
            col0 - window.col_off:col1 - window.col_off] = source.read(1, window=inner)
    return out


class SharedSceneReader:
    """Downloads each scene once for the whole group bbox; bands in parallel threads."""

    def __init__(self, group_bounds, pool, legacy_reproject=False):
        self.group_bounds = group_bounds
        self.pool = pool
        self.legacy_reproject = legacy_reproject
        self.cache = {}
        self.reads = 0
        self.bytes_read = 0

    def _read_asset(self, asset):
        """Read one band window; retry truncated or failed downloads with a fresh open."""
        for attempt in range(1, READ_ATTEMPTS + 1):
            try:
                return self._read_asset_once(asset)
            except (rasterio.errors.RasterioError, OSError) as exc:
                if attempt == READ_ATTEMPTS:
                    raise
                wait_seconds = 2 * attempt ** 2 + random.uniform(0, 1)
                print(f"Read failed ({attempt}/{READ_ATTEMPTS}), retrying in {wait_seconds:.0f} s: "
                      f"{asset['href']}: {str(exc).splitlines()[0][:200]}", flush=True)
                time.sleep(wait_seconds)

    def _read_asset_once(self, asset):
        left, bottom, right, top = self.group_bounds
        with rasterio.open(asset["href"]) as source:
            bounds = transform_bounds(WORK_CRS, source.crs, left - 40, bottom - 40, right + 40, top + 40)
            window = window_from_bounds(*bounds, transform=source.transform)
            window = Window(math.floor(window.col_off), math.floor(window.row_off),
                            math.ceil(window.width) + 2, math.ceil(window.height) + 2)
            raw = read_padded(source, window)
            return raw, source.window_transform(window), source.crs.to_string()

    def _load_scene(self, scene):
        futures = {name: self.pool.submit(self._read_asset, scene["assets"][asset_name])
                   for name, asset_name in ASSETS.items()}
        result = {}
        for name, future in futures.items():
            raw, source_grid, source_crs = future.result()
            meta = scene["assets"][ASSETS[name]]["raster:bands"][0]
            result[name] = (raw, source_grid, source_crs, meta)
            self.reads += 1
            self.bytes_read += raw.nbytes
        return result

    def __call__(self, scene, stand):
        scene_id = scene["id"]
        if scene_id not in self.cache:
            self.cache[scene_id] = self._load_scene(scene)
        result = {}
        valid = np.ones(stand.cell_x.size, dtype=bool)
        for name, (raw, source_grid, source_crs, meta) in self.cache[scene_id].items():
            if self.legacy_reproject:
                array = np.zeros(stand.shape, dtype=raw.dtype)
                reproject(raw, array, src_transform=source_grid, src_crs=source_crs,
                          dst_transform=stand.grid, dst_crs=WORK_CRS,
                          src_nodata=meta.get("nodata", 0), dst_nodata=0,
                          resampling=Resampling.nearest)
                values = array[stand.inside]
            else:
                rows, cols, ok = stand.lookup(source_crs, source_grid, raw.shape)
                values = np.where(ok, raw[rows, cols], 0)
                nodata = meta.get("nodata", 0)
                if nodata is not None and nodata != 0:
                    values = np.where(values == nodata, 0, values)
            valid &= values != 0
            result[name] = values if name == "SCL" else np.maximum(
                values.astype(np.float64) * meta["scale"] + meta["offset"], 0
            )
        return result, valid


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_groups(frame, coverage, year, count, cell_size, group_size, subregion=None):
    """Select dense cells first; one group per cell unless --group-size caps it."""
    duplicated = frame[frame.stand_id.duplicated(keep=False)]
    for ident, rows in duplicated.groupby("stand_id"):
        first = rows.geometry.iloc[0]
        if any(not first.equals(geometry) for geometry in rows.geometry.iloc[1:]):
            raise ValueError(f"ID {ident} has different geometries; cannot safely choose one")
    frame = frame.drop_duplicates("stand_id", keep="first").copy()
    if subregion is not None:
        frame = frame[frame.subregion == subregion]
    intervals = list(windows_for(year))
    needed = frame.stand_id.map(lambda ident: any(
        not is_covered(coverage, ident, begin, finish) for begin, finish in intervals
    ))
    frame = frame[needed].to_crs(WORK_CRS)
    centres = frame.geometry.centroid
    frame["cell_x"] = (centres.x // cell_size).astype(int)
    frame["cell_y"] = (centres.y // cell_size).astype(int)
    cells = sorted(frame.groupby(["cell_x", "cell_y"]), key=lambda pair: (-len(pair[1]), pair[0]))
    groups = []
    remaining = count
    for (gx, gy), members in cells:
        if remaining <= 0:
            break
        members = members.head(remaining)
        size = group_size or len(members)
        for offset in range(0, len(members), size):
            part = members.iloc[offset:offset + size]
            key = f"{gx}_{gy}" if size >= len(members) else f"{gx}_{gy}_{offset // size}"
            groups.append({"key": key, "ids": [float(value) for value in part.stand_id]})
        remaining -= len(members)
    return groups, frame


def process_group(folder, group, *args):
    """Run one group; an error fails only this group (retried on the next run), not the whole run."""
    failed_path = folder / "groups" / group["key"] / "failed.json"
    try:
        result = _process_group(folder, group, *args)
    except Exception as exc:
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(failed_path, {"group": group["key"], "error": repr(exc)[:2000],
                                  "traceback": traceback.format_exc()[-5000:]})
        return {"group": group["key"], "status": "failed", "error": str(exc).splitlines()[0][:300]}
    if failed_path.exists():
        failed_path.unlink()
    return result


def _process_group(folder, group, records, scenes, year, coverage, window_limit, legacy_reproject):
    """One worker owns one group directory; a window file is its checkpoint."""
    group_dir = folder / "groups" / group["key"]
    group_dir.mkdir(parents=True, exist_ok=True)
    if (group_dir / "done.json").exists():
        return {"group": group["key"], "status": "already_complete"}
    t0 = time.monotonic()
    stands = [Stand(*record) for record in records]
    bounds = (min(stand.geometry.bounds[0] for stand in stands),
              min(stand.geometry.bounds[1] for stand in stands),
              max(stand.geometry.bounds[2] for stand in stands),
              max(stand.geometry.bounds[3] for stand in stands))
    for scene in scenes:
        scene["shape"] = shapely_shape(scene["geometry"])
    intervals = list(windows_for(year))
    worked = 0
    total_asset_reads = 0
    with ThreadPoolExecutor(max_workers=ASSET_THREADS) as pool:
        for begin, finish in intervals:
            path = group_dir / f"{begin}.json"
            if path.exists():
                continue
            start, end = utc_date(begin), utc_date(finish)
            window_scenes = [scene for scene in scenes if start <= scene["properties"]["datetime"] < end]
            required = [stand for stand in stands if not is_covered(coverage, stand.ident, begin, finish)]
            reader = SharedSceneReader(bounds, pool, legacy_reproject)
            rows, audits = [], []
            for stand in required:
                row, audit = calculate(stand, start, end, window_scenes, reader)
                if audit["candidate_scenes"]:
                    rows.append(row)
                audit["date_from"] = begin
                audits.append(audit)
            total_asset_reads += reader.reads
            atomic_json(path, {"rows": rows, "audits": audits, "asset_reads": reader.reads})
            worked += 1
            if window_limit is not None and worked >= window_limit:
                return {"group": group["key"], "status": "partial", "saved_windows": worked,
                        "asset_reads": total_asset_reads, "seconds": round(time.monotonic() - t0, 1)}
    rows, audits = [], []
    for begin, finish in intervals:
        item = json.loads((group_dir / f"{begin}.json").read_text(encoding="utf-8"))
        rows.extend(item["rows"])
        audits.extend(item["audits"])
    atomic_csv(group_dir / "measurements.csv", COLUMNS, rows)
    atomic_csv(group_dir / "coverage.csv", ["id", "covered_from", "covered_to"],
               [{"id": str(stand.ident), "covered_from": f"{year}-01-01", "covered_to": f"{year}-12-31"}
                for stand in stands])
    atomic_json(group_dir / "done.json", {"group": group["key"], "stands": len(stands),
                                           "rows": len(rows), "asset_reads": total_asset_reads,
                                           "seconds": round(time.monotonic() - t0, 1)})
    return {"group": group["key"], "status": "complete", "stands": len(stands),
            "rows": len(rows), "asset_reads": total_asset_reads,
            "seconds": round(time.monotonic() - t0, 1)}


def concatenate_csvs(destination, sources):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as target:
        for index, path in enumerate(sources):
            with path.open("rb") as source:
                header = source.readline()
                if index == 0:
                    target.write(header)
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    target.write(block)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, destination)


def finalize(folder, manifest):
    completed = [group for group in manifest["groups"]
                 if (folder / "groups" / group["key"] / "done.json").exists()]
    if not completed:
        atomic_json(folder / "progress.json", {"groups_complete": 0, "groups_total": len(manifest["groups"])})
        return
    measurements = [folder / "groups" / group["key"] / "measurements.csv" for group in completed]
    coverage = [folder / "coverage_input.csv"] + [
        folder / "groups" / group["key"] / "coverage.csv" for group in completed
    ]
    concatenate_csvs(folder / "sentinel2_aws_fast.csv", measurements)
    concatenate_csvs(folder / "sentinel2_10day_timeseries_coverage.csv", coverage)
    progress_only(folder, manifest)


def progress_only(folder, manifest, started=None, stands_at_start=0):
    completed = [group for group in manifest["groups"]
                 if (folder / "groups" / group["key"] / "done.json").exists()]
    details = [json.loads((folder / "groups" / group["key"] / "done.json").read_text())
               for group in completed]
    stands_complete = sum(item["stands"] for item in details)
    progress = {
        "groups_complete": len(completed), "groups_total": len(manifest["groups"]),
        "stands_complete": stands_complete,
        "stands_total": sum(len(group["ids"]) for group in manifest["groups"]),
        "measurement_rows": sum(item["rows"] for item in details),
        "asset_reads": sum(item["asset_reads"] for item in details),
    }
    if started is not None:
        hours = (time.monotonic() - started) / 3600
        if hours > 0:
            progress["stands_per_hour_this_session"] = round((stands_complete - stands_at_start) / hours)
    atomic_json(folder / "progress.json", progress)
    return progress


def optional_column(row, column):
    return getattr(row, column) if column in row._fields else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpkg", required=True, type=Path)
    parser.add_argument("--coverage-file", required=True, type=Path)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--next", type=int, required=True, help="Missing stands to select, dense cells first")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4, help="Parallel groups (processes)")
    parser.add_argument("--id-col", default="id_left", help="Stand ID column (id_left or id)")
    parser.add_argument("--subregion", help="Optional subregion name for separate team runs")
    parser.add_argument("--cell-metres", type=int, default=20000,
                        help="Grouping cell size; 20 km cells waste less of each downloaded image block")
    parser.add_argument("--group-size", type=int, default=None,
                        help="Optional cap on stands per group; default is the whole cell")
    parser.add_argument("--max-groups-this-run", type=int)
    parser.add_argument("--max-windows-per-group", type=int, help="For a short checkpoint test")
    parser.add_argument("--legacy-reproject", action="store_true",
                        help="Use the old per-stand rasterio reproject (slower; for comparison)")
    args = parser.parse_args()
    if args.year != 2025 or args.next < 1 or args.workers < 1 or (args.group_size is not None and args.group_size < 1):
        parser.error("Use year 2025 and positive counts")
    for path in (args.gpkg, args.coverage_file):
        if not path.is_file():
            parser.error(f"Input file missing: {path.resolve()}")
    folder = args.output_dir
    run_path = folder / "run.json"
    settings = {"gpkg": str(args.gpkg.resolve()), "year": args.year, "next": args.next,
                "coverage_sha256": sha256_file(args.coverage_file),
                "cell_metres": args.cell_metres, "group_size": args.group_size,
                "subregion": args.subregion, "id_col": args.id_col}
    info_columns = set(gpd.read_file(args.gpkg, rows=1).columns)
    if args.id_col not in info_columns:
        parser.error(f"Geopackage has no {args.id_col!r} column")
    if args.subregion is not None and "subregion" not in info_columns:
        parser.error("--subregion needs a 'subregion' column")
    read_columns = [column for column in (args.id_col, "target", "dataset_split", "subregion")
                    if column in info_columns]
    if run_path.exists():
        manifest = json.loads(run_path.read_text(encoding="utf-8"))
        if any(manifest.get(key) != value for key, value in settings.items()):
            parser.error("Existing output folder has different source inputs or settings")
    else:
        if folder.exists() and any(folder.iterdir()):
            parser.error("Output folder is not empty")
        _, original_intervals = load_coverage(args.coverage_file)
        frame = gpd.read_file(args.gpkg, columns=read_columns)
        if frame.crs is None:
            parser.error("Geopackage has no coordinate system")
        frame["stand_id"] = frame[args.id_col].astype(float)
        groups, _ = make_groups(frame, original_intervals, args.year,
                                args.next, args.cell_metres, args.group_size, args.subregion)
        del frame
        if not groups:
            parser.error("No uncovered stands found")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "groups").mkdir(exist_ok=True)
        shutil.copyfile(args.coverage_file, folder / "coverage_input.csv")
        manifest = {**settings, "groups": groups}
        atomic_json(run_path, manifest)
        print(f"Selected {sum(len(group['ids']) for group in groups)} stands in {len(groups)} spatial groups", flush=True)
    _, coverage = load_coverage(folder / "coverage_input.csv")
    selected_ids = {ident for group in manifest["groups"] for ident in group["ids"]}
    all_frame = gpd.read_file(args.gpkg, columns=read_columns)
    all_frame["stand_id"] = all_frame[args.id_col].astype(float)
    all_frame = all_frame[all_frame.stand_id.isin(selected_ids)]
    all_frame = all_frame.drop_duplicates("stand_id", keep="first").to_crs(WORK_CRS)
    if all_frame.stand_id.nunique() != len(selected_ids):
        raise RuntimeError("Selected stand IDs no longer match the geopackage")
    all_bounds = [float(value) for value in all_frame.total_bounds]
    id_digest = hashlib.sha256(",".join(map(str, sorted(selected_ids))).encode()).hexdigest()
    catalog_expected = {"bounds": all_bounds, "id_sha256": id_digest, "year": args.year}
    catalog_path = folder / "catalog.json"
    catalog_meta_path = folder / "catalog_meta.json"
    if catalog_path.exists():
        if not catalog_meta_path.exists():
            raise RuntimeError("Catalogue predates full-area validation; repair it before resuming")
        catalog_meta = json.loads(catalog_meta_path.read_text(encoding="utf-8"))
        if any(catalog_meta.get(key) != value for key, value in catalog_expected.items()):
            raise RuntimeError("Catalogue does not match every selected stand")
        if catalog_meta.get("catalog_sha256") != sha256_file(catalog_path):
            raise RuntimeError("Catalogue contents changed after validation")
    else:
        scenes = search_scenes(box(*all_bounds), utc_date(f"{args.year}-01-01"),
                               utc_date(f"{args.year}-12-31"))
        atomic_json(catalog_path, scenes)
        atomic_json(catalog_meta_path, {**catalog_expected, "catalog_sha256": sha256_file(catalog_path)})
        print(f"Catalogue: {len(scenes)} annual candidate scenes for all selected stands", flush=True)
    all_scenes = [slim_scene(scene) for scene in json.loads(catalog_path.read_text(encoding="utf-8"))]
    scene_shapes = [shapely_shape(scene["geometry"]) for scene in all_scenes]
    pending = [group for group in manifest["groups"]
               if not (folder / "groups" / group["key"] / "done.json").exists()]
    if args.max_groups_this_run is not None:
        pending = pending[:args.max_groups_this_run]
    if not pending:
        finalize(folder, manifest)
        if all((folder / "groups" / group["key"] / "done.json").exists()
               for group in manifest["groups"]):
            print("All selected groups complete", flush=True)
        else:
            print("No groups selected for this session; existing results finalized", flush=True)
        return
    wanted = {ident for group in pending for ident in group["ids"]}
    frame = all_frame[all_frame.stand_id.isin(wanted)]
    stands = {row.stand_id: (row.stand_id, row.geometry, optional_column(row, "target"),
                             optional_column(row, "dataset_split"), optional_column(row, "subregion"))
              for row in frame.itertuples(index=False)}
    jobs = []
    for group in pending:
        records = [stands[ident] for ident in group["ids"]]
        left = min(record[1].bounds[0] for record in records)
        bottom = min(record[1].bounds[1] for record in records)
        right = max(record[1].bounds[2] for record in records)
        top = max(record[1].bounds[3] for record in records)
        group_geo = gpd.GeoSeries([box(left, bottom, right, top)], crs=WORK_CRS).to_crs(4326).iloc[0]
        scenes = [scene for scene, footprint in zip(all_scenes, scene_shapes) if footprint.intersects(group_geo)]
        subset = {ident: coverage.get(ident, []) for ident in group["ids"]}
        jobs.append((folder, group, records, scenes, args.year, subset,
                     args.max_windows_per_group, args.legacy_reproject))
    started = time.monotonic()
    stands_at_start = progress_only(folder, manifest)["stands_complete"]
    failed = 0
    print(f"Groups this session: {len(jobs)}; workers: {args.workers}", flush=True)
    if args.workers == 1:
        for job in jobs:
            result = process_group(*job)
            failed += result.get("status") == "failed"
            print(result, flush=True)
            progress_only(folder, manifest, started, stands_at_start)
    else:
        pool = ProcessPoolExecutor(max_workers=args.workers)
        jobs_iter = iter(jobs)
        active = set()
        aborted = False
        try:
            for _ in range(args.workers):
                job = next(jobs_iter, None)
                if job is not None:
                    active.add(pool.submit(process_group, *job))
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    result = future.result()
                    failed += result.get("status") == "failed"
                    print(result, flush=True)
                    progress = progress_only(folder, manifest, started, stands_at_start)
                    print(f"  stands {progress['stands_complete']}/{progress['stands_total']}, "
                          f"{progress.get('stands_per_hour_this_session', 0)} stands/hour this session",
                          flush=True)
                    job = next(jobs_iter, None)
                    if job is not None:
                        active.add(pool.submit(process_group, *job))
        except BaseException:
            aborted = True
            for future in active:
                future.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=aborted)
    finalize(folder, manifest)
    print("Progress:", (folder / "progress.json").read_text(encoding="utf-8"), flush=True)
    if failed:
        print(f"{failed} group(s) failed (see groups/*/failed.json); run the same command again to retry them.",
              flush=True)


if __name__ == "__main__":
    main()
