"""Download 2025 Sentinel-2 statistics from AWS with shared reads and checkpoints.

Single-file version for the project repository. It preserves the tested AWS
pilot method and writes completed stands' measurements and coverage separately.
Requires geopandas, numpy, rasterio, requests, and shapely.

Example from the repo root (one line):
python scripts/download_sentinel2_aws.py --gpkg data/processed/final_split_clean.gpkg --coverage-file data/intermediate/sentinel2_10day_timeseries_coverage.csv --year 2025 --next 40000 --workers 2 --output-dir aws_fast_2025_next
"""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import rasterio
import requests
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
    geographic = gpd.GeoSeries([geometry], crs="EPSG:32635").to_crs("EPSG:4326").iloc[0]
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


def read_scene(scene, geometry, grid, shape):
    result = {}
    source_valid = np.ones(shape, dtype=bool)
    for name, asset_name in ASSETS.items():
        asset = scene["assets"][asset_name]
        metadata = asset["raster:bands"][0]
        with rasterio.open(asset["href"]) as source:
            left, bottom, right, top = geometry.bounds
            bounds = transform_bounds("EPSG:32635", source.crs, left - 40, bottom - 40, right + 40, top + 40)
            window = window_from_bounds(*bounds, transform=source.transform)
            window = Window(math.floor(window.col_off), math.floor(window.row_off),
                            math.ceil(window.width) + 2, math.ceil(window.height) + 2)
            raw = source.read(1, window=window, boundless=True, fill_value=0)
            source_grid = source.window_transform(window)
            source_crs = source.crs
        resampled = np.zeros(shape, dtype=raw.dtype)
        reproject(
            raw, resampled, src_transform=source_grid, src_crs=source_crs,
            dst_transform=grid, dst_crs="EPSG:32635",
            src_nodata=metadata.get("nodata", 0), dst_nodata=0,
            resampling=Resampling.nearest,
        )
        source_valid &= resampled != 0
        if name == "SCL":
            result[name] = resampled
        else:
            result[name] = np.maximum(
                resampled.astype(np.float64) * metadata["scale"] + metadata["offset"], 0
            )
    return result, source_valid


def calculate(stand, start, end, candidate_scenes=None, scene_reader=None):
    geometry = stand.geometry
    grid, inside = grid_and_mask(geometry)
    shape = inside.shape
    if candidate_scenes is None:
        scenes = search_scenes(geometry, start, end)
    else:
        geographic = gpd.GeoSeries([geometry], crs="EPSG:32635").to_crs("EPSG:4326").iloc[0]
        from shapely.geometry import shape as shapely_shape
        scenes = [
            item for item in candidate_scenes
            if start <= item["properties"]["datetime"] < end
            and ("geometry" not in item or shapely_shape(item["geometry"]).intersects(geographic))
        ]
    mosaic = {name: np.zeros(shape, dtype=np.float64) for name in ASSETS}
    filled = np.zeros(shape, dtype=bool)
    used = []
    for scene in scenes:
        data, source_valid = (scene_reader or read_scene)(scene, geometry, grid, shape)
        take = source_valid & ~filled
        for name in ASSETS:
            mosaic[name][take] = data[name][take]
        filled |= take
        used.append(scene["id"])
        if filled[inside].all():
            break
    valid = inside & filled & np.isin(mosaic.pop("SCL"), (4, 5, 6))
    blue, red, rededge, nir, swir1, swir2 = (mosaic[name] for name in ("B2", "B4", "B5", "B8", "B11", "B12"))
    features = dict(mosaic)
    features.update({
        "NDVI": (nir - red) / (nir + red + 1e-6),
        "NDRE": (nir - rededge) / (nir + rededge + 1e-6),
        "NDMI": (nir - swir1) / (nir + swir1 + 1e-6),
        "NBR": (nir - swir2) / (nir + swir2 + 1e-6),
        "EVI": 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + 1e-6),
        "CIRE": nir / (rededge + 1e-6) - 1,
    })
    row = {"id": stand.id_left, "date_from": start, "date_to": end,
           "target": stand.target, "split": stand.dataset_split, "subregion": stand.subregion}
    for name in NAMES:
        values = features[name].astype("float32")[valid]
        row[f"{name}_mean"] = float(np.mean(values, dtype="float64")) if len(values) else None
        row[f"{name}_median"] = float(np.median(values)) if len(values) else None
    audit = {"id": str(stand.id_left), "grid_width": shape[1], "grid_height": shape[0],
             "polygon_cells": int(inside.sum()), "valid_pixels": int(valid.sum()),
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


class SharedSceneReader:
    def __init__(self, group_bounds):
        self.group_bounds = group_bounds
        self.cache = {}
        self.reads = 0
        self.bytes_read = 0

    def _load_scene(self, scene):
        result = {}
        left, bottom, right, top = self.group_bounds
        for name, asset_name in ASSETS.items():
            asset = scene["assets"][asset_name]
            meta = asset["raster:bands"][0]
            with rasterio.open(asset["href"]) as source:
                bounds = transform_bounds("EPSG:32635", source.crs,
                                          left - 40, bottom - 40, right + 40, top + 40)
                window = window_from_bounds(*bounds, transform=source.transform)
                window = Window(math.floor(window.col_off), math.floor(window.row_off),
                                math.ceil(window.width) + 2, math.ceil(window.height) + 2)
                raw = source.read(1, window=window, boundless=True, fill_value=0)
                source_grid = source.window_transform(window)
                source_crs = source.crs
            result[name] = (raw, source_grid, source_crs, meta)
            self.reads += 1
            self.bytes_read += raw.nbytes
        return result

    def __call__(self, scene, geometry, grid, shape):
        scene_id = scene["id"]
        if scene_id not in self.cache:
            self.cache[scene_id] = self._load_scene(scene)
        result = {}
        valid = np.ones(shape, dtype=bool)
        for name, (raw, source_grid, source_crs, meta) in self.cache[scene_id].items():
            array = np.zeros(shape, dtype=raw.dtype)
            reproject(raw, array, src_transform=source_grid, src_crs=source_crs,
                      dst_transform=grid, dst_crs="EPSG:32635",
                      src_nodata=meta.get("nodata", 0), dst_nodata=0,
                      resampling=Resampling.nearest)
            valid &= array != 0
            result[name] = array if name == "SCL" else np.maximum(
                array.astype(np.float64) * meta["scale"] + meta["offset"], 0
            )
        return result, valid


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_groups(frame, coverage, year, count, cell_size, group_size, subregion=None):
    """Select dense cells first so a small demo still shares image reads."""
    duplicated = frame[frame.id_left.duplicated(keep=False)]
    for ident, rows in duplicated.groupby("id_left"):
        first = rows.geometry.iloc[0]
        if any(not first.equals(geometry) for geometry in rows.geometry.iloc[1:]):
            raise ValueError(f"ID {ident} has different geometries; cannot safely choose one")
    frame = frame.drop_duplicates("id_left", keep="first").copy()
    if subregion is not None:
        frame = frame[frame.subregion == subregion]
    intervals = list(windows_for(year))
    needed = frame.id_left.map(lambda ident: any(
        not is_covered(coverage, ident, begin, finish) for begin, finish in intervals
    ))
    frame = frame[needed].to_crs(32635)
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
        for offset in range(0, len(members), group_size):
            part = members.iloc[offset:offset + group_size]
            groups.append({"key": f"{gx}_{gy}_{offset // group_size}",
                           "ids": [float(value) for value in part.id_left]})
        remaining -= len(members)
    return groups, frame


def process_group(folder, group, records, catalog_path, year, coverage, window_limit):
    """One worker owns one group directory; a window file is its checkpoint."""
    group_dir = folder / "groups" / group["key"]
    group_dir.mkdir(parents=True, exist_ok=True)
    if (group_dir / "done.json").exists():
        return {"group": group["key"], "status": "already_complete"}
    all_scenes = json.loads(catalog_path.read_text(encoding="utf-8"))
    left = min(record.geometry.bounds[0] for record in records)
    bottom = min(record.geometry.bounds[1] for record in records)
    right = max(record.geometry.bounds[2] for record in records)
    top = max(record.geometry.bounds[3] for record in records)
    bounds = (left, bottom, right, top)
    group_geo = gpd.GeoSeries([box(*bounds)], crs=32635).to_crs(4326).iloc[0]
    scenes = [scene for scene in all_scenes if shapely_shape(scene["geometry"]).intersects(group_geo)]
    intervals = list(windows_for(year))
    worked = 0
    total_asset_reads = 0
    t0 = time.monotonic()
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="2"):
        for begin, finish in intervals:
            path = group_dir / f"{begin}.json"
            if path.exists():
                continue
            required = [stand for stand in records if not is_covered(coverage, stand.id_left, begin, finish)]
            reader = SharedSceneReader(bounds)
            rows, audits = [], []
            for stand in required:
                row, audit = calculate(stand, utc_date(begin), utc_date(finish),
                                       candidate_scenes=scenes, scene_reader=reader)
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
               [{"id": str(stand.id_left), "covered_from": f"{year}-01-01", "covered_to": f"{year}-12-31"}
                for stand in records])
    atomic_json(group_dir / "done.json", {"group": group["key"], "stands": len(records),
                                           "rows": len(rows), "asset_reads": total_asset_reads,
                                           "seconds": round(time.monotonic() - t0, 1)})
    return {"group": group["key"], "status": "complete", "stands": len(records),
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
    total = [json.loads((folder / "groups" / group["key"] / "done.json").read_text())
             for group in completed]
    atomic_json(folder / "progress.json", {
        "groups_complete": len(completed), "groups_total": len(manifest["groups"]),
        "stands_complete": sum(item["stands"] for item in total),
        "stands_total": sum(len(group["ids"]) for group in manifest["groups"]),
        "measurement_rows": sum(item["rows"] for item in total),
        "asset_reads": sum(item["asset_reads"] for item in total),
    })


def progress_only(folder, manifest):
    completed = [group for group in manifest["groups"]
                 if (folder / "groups" / group["key"] / "done.json").exists()]
    details = [json.loads((folder / "groups" / group["key"] / "done.json").read_text())
               for group in completed]
    atomic_json(folder / "progress.json", {
        "groups_complete": len(completed), "groups_total": len(manifest["groups"]),
        "stands_complete": sum(item["stands"] for item in details),
        "stands_total": sum(len(group["ids"]) for group in manifest["groups"]),
        "measurement_rows": sum(item["rows"] for item in details),
        "asset_reads": sum(item["asset_reads"] for item in details),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpkg", required=True, type=Path)
    parser.add_argument("--coverage-file", required=True, type=Path)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--next", type=int, required=True, help="Missing stands to select, dense cells first")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--subregion", choices=["Subregion6", "Subregion7", "Subregion8"],
                        help="Optional region for separate team runs")
    parser.add_argument("--cell-metres", type=int, default=5000)
    parser.add_argument("--group-size", type=int, default=50)
    parser.add_argument("--max-groups-this-run", type=int)
    parser.add_argument("--max-windows-per-group", type=int, help="For a short checkpoint test")
    args = parser.parse_args()
    if args.year != 2025 or args.next < 1 or args.workers < 1 or args.group_size < 1:
        parser.error("Use year 2025 and positive counts")
    if not args.gpkg.is_file() or not args.coverage_file.is_file():
        parser.error("Input files missing")
    folder = args.output_dir
    run_path = folder / "run.json"
    settings = {"gpkg": str(args.gpkg.resolve()), "year": args.year, "next": args.next,
                "coverage_sha256": sha256_file(args.coverage_file),
                "cell_metres": args.cell_metres, "group_size": args.group_size,
                "subregion": args.subregion}
    if run_path.exists():
        manifest = json.loads(run_path.read_text(encoding="utf-8"))
        if any(manifest.get(key) != value for key, value in settings.items()):
            parser.error("Existing output folder has different source inputs or settings")
        source_coverage = folder / "coverage_input.csv"
    else:
        if folder.exists() and any(folder.iterdir()):
            parser.error("Output folder is not empty")
        original_rows, original_intervals = load_coverage(args.coverage_file)
        frame = gpd.read_file(args.gpkg)
        if frame.crs is None:
            parser.error("Geopackage has no coordinate system")
        groups, _ = make_groups(frame, original_intervals, args.year,
                                args.next, args.cell_metres, args.group_size, args.subregion)
        if not groups:
            parser.error("No uncovered stands found")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "groups").mkdir(exist_ok=True)
        shutil.copyfile(args.coverage_file, folder / "coverage_input.csv")
        manifest = {**settings, "groups": groups}
        atomic_json(run_path, manifest)
        source_coverage = folder / "coverage_input.csv"
        print(f"Selected {sum(len(group['ids']) for group in groups)} stands in {len(groups)} spatial groups", flush=True)
    _, coverage = load_coverage(source_coverage)
    selected_ids = {ident for group in manifest["groups"] for ident in group["ids"]}
    all_frame = gpd.read_file(args.gpkg).drop_duplicates("id_left", keep="first").to_crs(32635)
    all_frame = all_frame[all_frame.id_left.astype(float).isin(selected_ids)]
    if all_frame.id_left.nunique() != len(selected_ids):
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
    frame = all_frame[all_frame.id_left.astype(float).isin(wanted)]
    stands = {float(row.id_left): SimpleNamespace(id_left=float(row.id_left),
              geometry=row.geometry, target=row.target, dataset_split=row.dataset_split,
              subregion=row.subregion) for row in frame.itertuples(index=False)}
    jobs = []
    for group in pending:
        records = [stands[ident] for ident in group["ids"]]
        subset = {ident: coverage.get(ident, []) for ident in group["ids"]}
        jobs.append((folder, group, records, catalog_path, args.year, subset, args.max_windows_per_group))
    if args.workers == 1:
        for job in jobs:
            result = process_group(*job)
            print(result, flush=True)
            progress_only(folder, manifest)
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
                    print(future.result(), flush=True)
                    progress_only(folder, manifest)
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


if __name__ == "__main__":
    main()
