"""Build unique and spatially split Sentinel-2 inputs from valid Metsaregister stands.

Streaming version for the full 2022+ polygon CSV (~700k rows). Only the
attribute table and per-stand centroids/subregion pairs are held in memory;
GeoJSON geometry is parsed and written chunk by chunk.

* No minimum-area or species-purity filter is applied.
* Duplicate IDs keep the newest numeric ``versioon``, then highest ``sys_id``.
* The unique GeoPackage (one row per ID) is the Sentinel-2 request input.
* The split GeoPackage assigns each stand to ONE subregion by default
  (``--assignment single``): the subregion containing its centroid; if several
  (overlapping rectangles) or none (border stand) contain it, the intersecting
  subregion whose centre is nearest the stand centroid. ``--assignment all``
  restores one row per intersecting subregion.
  Each subregion is split independently as in ``scripts/split.py``: 5 km
  centroid grid groups, GroupShuffleSplit 70/30 then 50/50, random_state=42.
* Both outputs are written to ``*.tmp.gpkg``, validated, then renamed.

Pass 1 reads attributes and resolves duplicates. Pass 2 parses geometry to get
centroids and subregion intersections. Pass 3 parses geometry again and streams
rows into both GeoPackages.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pyproj
import shapely
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS


INPUT = PATHS.intermediate / "Metsaregister_Eraldised_2022_valid_polygons.csv"
SUBREGION_FOLDER = PATHS.raw / "Subregions"
UNIQUE_OUTPUT = PATHS.processed / "Metsaregister_2022_valid_unique.gpkg"
SPLIT_OUTPUT = PATHS.processed / "Metsaregister_2022_valid_split.gpkg"
UNIQUE_OUTPUT_LAYER = "Metsaregister_2022_valid_unique"
SPLIT_OUTPUT_LAYER = "Metsaregister_2022_valid_split"
CRS = "EPSG:3301"
GRID_SIZE_M = 5000
RANDOM_STATE = 42
MIN_SUBREGION_ROWS = 20
CHUNKSIZE = 20000
SPLITS = ("train", "val", "test")


def temporary_path(output: Path) -> Path:
    return output.with_name(output.stem + ".tmp" + output.suffix)


def remove_gpkg(path: Path) -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        candidate = Path(str(path) + suffix)
        if candidate.exists():
            candidate.unlink()


# ---------------------------------------------------------------- pass 1


def read_attributes(source: Path) -> pd.DataFrame:
    """Read all non-geometry columns; index is the CSV data-row number."""
    header = pd.read_csv(source, nrows=0, encoding="utf-8-sig").columns
    if "geometry" not in header or "id" not in header:
        raise ValueError("Input CSV must contain 'id' and 'geometry' columns")
    columns = [column for column in header if column != "geometry"]
    attributes = pd.read_csv(
        source, usecols=columns, dtype={"id": "string"}, encoding="utf-8-sig", low_memory=False
    )[columns]
    if attributes["id"].isna().any():
        raise ValueError("Input contains rows without an ID")
    attributes["versioon"] = pd.to_numeric(attributes["versioon"], errors="raise")
    attributes["sys_id"] = pd.to_numeric(attributes["sys_id"], errors="raise")
    if attributes[["versioon", "sys_id"]].isna().any().any():
        raise ValueError("versioon/sys_id must be numeric and non-missing")
    return attributes


def select_latest(attributes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep newest versioon, then highest sys_id, per ID. Returns (unique, duplicate report)."""
    ordered = attributes.sort_values(["id", "versioon", "sys_id"], kind="mergesort")
    keep = ~ordered.duplicated("id", keep="last")
    duplicated = ordered[ordered["id"].duplicated(keep=False)]
    report = duplicated[["id", "versioon", "sys_id"]].copy()
    report["kept"] = keep.loc[duplicated.index].to_numpy()
    tied = duplicated.duplicated(["id", "versioon", "sys_id"], keep=False)
    if tied.any():
        raise ValueError(f"Unresolvable duplicate rows (same id, versioon, sys_id): {duplicated[tied]}")
    unique = ordered[keep].sort_index()
    if not unique["id"].is_unique or unique["id"].nunique() != attributes["id"].nunique():
        raise ValueError("Duplicate resolution did not yield one row per ID")
    return unique, report


# ---------------------------------------------------------------- geometry


def iter_geometry(source: Path, keep_rows: np.ndarray, chunksize: int):
    """Yield (row numbers, shapely geometries) for retained rows, chunk by chunk."""
    seen = 0
    for chunk in pd.read_csv(
        source,
        usecols=["geometry"],
        dtype={"geometry": "string"},
        encoding="utf-8-sig",
        chunksize=chunksize,
    ):
        rows = chunk.index.to_numpy()
        if rows[0] != seen:
            raise RuntimeError("CSV chunk row numbers are not contiguous")
        seen = rows[-1] + 1
        selected = keep_rows[rows]
        if not selected.any():
            continue
        text = chunk["geometry"][selected]
        if text.isna().any():
            raise ValueError(f"Missing geometry in CSV rows {rows[selected][text.isna().to_numpy()][:5]}")
        geometry = shapely.from_geojson(text.to_numpy(dtype=object))
        types = shapely.get_type_id(geometry)
        if shapely.is_missing(geometry).any() or shapely.is_empty(geometry).any():
            raise ValueError("Stand table contains missing or empty geometry")
        if not np.isin(types, [3, 6]).all():  # Polygon, MultiPolygon
            raise ValueError("Stand table contains non-polygon geometry")
        yield rows[selected], geometry
    if seen != len(keep_rows):
        raise RuntimeError(f"Geometry pass read {seen} rows, attribute pass read {len(keep_rows)}")


def load_subregions(folder: Path) -> gpd.GeoDataFrame:
    regions = []
    for path in sorted(folder.glob("Subregion*.shp")):
        region = gpd.read_file(path)
        if region.crs is None:
            raise ValueError(f"{path.name} has no CRS")
        region = region.to_crs(CRS)
        geometry = region.geometry.values
        regions.append(gpd.GeoDataFrame({"subregion": [path.stem] * len(geometry)}, geometry=geometry, crs=CRS))
    if not regions:
        raise FileNotFoundError(f"No Subregion*.shp files found in {folder}")
    return gpd.GeoDataFrame(pd.concat(regions, ignore_index=True), crs=CRS)


def assign_subregions(source, source_rows, unique, subregions, chunksize, single=True) -> tuple[pd.DataFrame, dict]:
    """Return (id, subregion) rows with stand centroid x/y: one per stand if single, else one per intersection."""
    region_geometry = subregions.geometry.values
    region_centres = shapely.centroid(region_geometry)
    tree = shapely.STRtree(region_geometry)
    names = subregions["subregion"].to_numpy()
    ids = unique["id"]
    parts, processed = [], 0
    keep_rows = np.zeros(source_rows, dtype=bool)
    keep_rows[unique.index.to_numpy()] = True
    for rows, geometry in iter_geometry(source, keep_rows, chunksize):
        processed += len(rows)
        stand_index, region_index = tree.query(geometry, predicate="intersects")
        centroids = shapely.centroid(geometry[stand_index])
        parts.append(
            pd.DataFrame(
                {
                    "id": ids.loc[rows[stand_index]].to_numpy(),
                    "subregion": names[region_index],
                    "centroid_x": shapely.get_x(centroids),
                    "centroid_y": shapely.get_y(centroids),
                    "centroid_inside": shapely.contains(region_geometry[region_index], centroids),
                    "centre_distance": shapely.distance(region_centres[region_index], centroids),
                }
            )
        )
        print(f"  pass 2: {processed}/{len(unique)} stands", flush=True)
    if processed != len(unique):
        raise RuntimeError(f"Geometry pass saw {processed} stands, expected {len(unique)}")
    pairs = pd.concat(parts, ignore_index=True)
    pairs["id"] = pairs["id"].astype("string")
    before = len(pairs)
    pairs = pairs.drop_duplicates(["id", "subregion"])
    stats = {"repeated_subregion_pairs_dropped": int(before - len(pairs))}
    per_id = pairs.groupby("id").agg(intersecting=("subregion", "size"), containing=("centroid_inside", "sum"))
    stats["stands_intersecting_multiple_subregions"] = int((per_id["intersecting"] > 1).sum())
    if single:
        multiple = per_id["intersecting"] > 1
        stats["resolved_by_unique_centroid_subregion"] = int((multiple & (per_id["containing"] == 1)).sum())
        stats["resolved_by_nearest_centre_overlap"] = int((multiple & (per_id["containing"] > 1)).sum())
        stats["resolved_by_nearest_centre_border"] = int((multiple & (per_id["containing"] == 0)).sum())
        pairs = pairs.sort_values(["id", "centroid_inside", "centre_distance", "subregion"],
                                  ascending=[True, False, True, True], kind="mergesort")
        pairs = pairs.drop_duplicates("id", keep="first")
    pairs = pairs.drop(columns=["centroid_inside", "centre_distance"])
    pairs = pairs.sort_values(["subregion", "id"], ignore_index=True)
    return pairs, stats


# ---------------------------------------------------------------- split


def split_subregion(table: pd.DataFrame) -> pd.DataFrame:
    """Same grouping and GroupShuffleSplit sequence as scripts/split.py."""
    gx = (table["centroid_x"] // GRID_SIZE_M).astype(int)
    gy = (table["centroid_y"] // GRID_SIZE_M).astype(int)
    groups = gx.astype(str) + "_" + gy.astype(str)
    first = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_STATE)
    train_index, temporary_index = next(first.split(table, groups=groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=RANDOM_STATE)
    temporary_groups = groups.iloc[temporary_index]
    val_index, test_index = next(second.split(table.iloc[temporary_index], groups=temporary_groups))
    labels = np.empty(len(table), dtype=object)
    labels[train_index] = "train"
    labels[temporary_index[val_index]] = "val"
    labels[temporary_index[test_index]] = "test"
    out = table[["id", "subregion"]].copy()
    out["dataset_split"] = labels
    out["spatial_group"] = groups.to_numpy()
    return out


def build_splits(pairs: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for subregion, table in pairs.groupby("subregion", sort=True):
        if len(table) < MIN_SUBREGION_ROWS:
            raise ValueError(f"{subregion}: only {len(table)} stands, cannot split")
        split = split_subregion(table.reset_index(drop=True))
        leaking = split.groupby("spatial_group")["dataset_split"].nunique()
        if (leaking > 1).any():
            raise RuntimeError(f"{subregion}: spatial groups shared between splits")
        tables.append(split)
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- write


def write_outputs(source, source_rows, unique, assignments, unique_tmp, split_tmp, chunksize) -> None:
    keep_rows = np.zeros(source_rows, dtype=bool)
    keep_rows[unique.index.to_numpy()] = True
    assignment_columns = assignments[["id", "subregion", "dataset_split"]]
    first_unique, first_split, processed = True, True, 0
    for rows, geometry in iter_geometry(source, keep_rows, chunksize):
        processed += len(rows)
        part = gpd.GeoDataFrame(unique.loc[rows].reset_index(drop=True), geometry=geometry, crs=CRS)
        pyogrio.write_dataframe(
            part, unique_tmp, layer=UNIQUE_OUTPUT_LAYER, driver="GPKG",
            geometry_type="MultiPolygon", promote_to_multi=True, append=not first_unique,
        )
        first_unique = False
        split_part = part.merge(assignment_columns, on="id", how="inner", validate="one_to_many")
        if not split_part.empty:
            split_part = gpd.GeoDataFrame(split_part, geometry="geometry", crs=CRS)
            pyogrio.write_dataframe(
                split_part, split_tmp, layer=SPLIT_OUTPUT_LAYER, driver="GPKG",
                geometry_type="MultiPolygon", promote_to_multi=True, append=not first_split,
            )
            first_split = False
        print(f"  pass 3: {processed}/{len(unique)} stands written", flush=True)
    if processed != len(unique):
        raise RuntimeError(f"Wrote {processed} stands, expected {len(unique)}")


def validate_gpkg(path: Path, layer: str, columns: list[str]) -> pd.DataFrame:
    info = pyogrio.read_info(path, layer=layer)
    crs = info["crs"]
    if not crs or pyproj.CRS.from_user_input(crs).to_epsg() != 3301:
        raise RuntimeError(f"{path.name}: CRS is {crs}, expected {CRS}")
    if info["geometry_type"] != "MultiPolygon":
        raise RuntimeError(f"{path.name}: geometry type {info['geometry_type']}")
    table = pyogrio.read_dataframe(path, layer=layer, columns=columns, read_geometry=False)
    table["id"] = table["id"].astype("string")
    if len(table) != info["features"]:
        raise RuntimeError(f"{path.name}: feature count mismatch")
    return table


def validate_outputs(unique_tmp, split_tmp, unique, assignments, single=True) -> dict:
    written_unique = validate_gpkg(unique_tmp, UNIQUE_OUTPUT_LAYER, ["id", "versioon", "sys_id"])
    if len(written_unique) != len(unique) or not written_unique["id"].is_unique:
        raise RuntimeError("Unique GeoPackage row count or ID uniqueness check failed")
    expected = unique.set_index("id")[["versioon", "sys_id"]]
    written = written_unique.set_index("id").reindex(expected.index)
    if written.isna().any().any() or not np.allclose(written["versioon"], expected["versioon"], rtol=0, atol=0.5) \
            or not (written["sys_id"].astype("int64") == expected["sys_id"].astype("int64")).all():
        raise RuntimeError("Unique GeoPackage IDs/versions differ from the selected rows")

    written_split = validate_gpkg(split_tmp, SPLIT_OUTPUT_LAYER, ["id", "subregion", "dataset_split"])
    key = ["id", "subregion"]
    if single and written_split["id"].duplicated().any():
        raise RuntimeError("Split GeoPackage repeats a stand although --assignment single was used")
    if written_split.duplicated(key).any():
        raise RuntimeError("Split GeoPackage repeats an (id, subregion) pair")
    compare = written_split.merge(assignments[key + ["dataset_split"]], on=key, how="outer",
                                  suffixes=("_written", "_expected"), indicator=True)
    if (compare["_merge"] != "both").any() or \
            (compare["dataset_split_written"] != compare["dataset_split_expected"]).any():
        raise RuntimeError("Split GeoPackage assignments differ from computed splits")
    if not written_split["id"].isin(written_unique["id"]).all():
        raise RuntimeError("Split GeoPackage contains an ID missing from the unique GeoPackage")

    counts = written_split.groupby(["subregion", "dataset_split"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=list(SPLITS), fill_value=0)
    per_id = written_split.groupby("id").size()
    return {
        "unique_rows": int(len(written_unique)),
        "split_rows": int(len(written_split)),
        "split_unique_ids": int(per_id.size),
        "ids_in_multiple_subregions": int((per_id > 1).sum()),
        "subregion_overlap_rows": int(len(written_split) - per_id.size),
        "split_counts": {name: {k: int(v) for k, v in row.items()} for name, row in counts.iterrows()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--subregions", type=Path, default=SUBREGION_FOLDER)
    parser.add_argument("--unique-output", type=Path, default=UNIQUE_OUTPUT)
    parser.add_argument("--split-output", type=Path, default=SPLIT_OUTPUT)
    parser.add_argument("--chunksize", type=int, default=CHUNKSIZE)
    parser.add_argument("--assignment", choices=["single", "all"], default="single",
                        help="single: one subregion per stand (default); all: every intersecting subregion")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs after validation")
    args = parser.parse_args()

    for output in (args.unique_output, args.split_output):
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"{output} exists; pass --overwrite to replace it")
    args.unique_output.parent.mkdir(parents=True, exist_ok=True)
    args.split_output.parent.mkdir(parents=True, exist_ok=True)
    unique_tmp, split_tmp = temporary_path(args.unique_output), temporary_path(args.split_output)
    remove_gpkg(unique_tmp)
    remove_gpkg(split_tmp)

    print("Pass 1: attributes and duplicate resolution", flush=True)
    attributes = read_attributes(args.input)
    unique, duplicate_report = select_latest(attributes)
    source_rows = len(attributes)
    duplicate_ids = duplicate_report["id"].nunique()
    print(f"  input rows {len(attributes)}, unique IDs {len(unique)}, duplicate IDs {duplicate_ids}")
    if not duplicate_report.empty:
        print(duplicate_report.to_string(index=False))
    del attributes

    print("Pass 2: centroids and subregion intersections", flush=True)
    subregions = load_subregions(args.subregions)
    single = args.assignment == "single"
    pairs, assignment_stats = assign_subregions(args.input, source_rows, unique, subregions, args.chunksize, single)
    assignments = build_splits(pairs)
    print(f"  (id, subregion) rows {len(assignments)}, stands in no subregion "
          f"{len(unique) - assignments['id'].nunique()}")

    print("Pass 3: writing temporary GeoPackages", flush=True)
    write_outputs(args.input, source_rows, unique, assignments, unique_tmp, split_tmp, args.chunksize)

    print("Validating temporary outputs", flush=True)
    report = validate_outputs(unique_tmp, split_tmp, unique, assignments, single)
    report.update({
        "input": str(args.input),
        "input_rows": int(source_rows),
        "duplicate_ids": int(duplicate_ids),
        "duplicate_rows_dropped": int(source_rows - len(unique)),
        "duplicate_resolution": duplicate_report.astype({"versioon": "float64"}).to_dict("records"),
        "stands_in_no_subregion": int(len(unique) - assignments["id"].nunique()),
        "assignment": args.assignment,
        **assignment_stats,
        "crs": CRS,
        "grid_size_m": GRID_SIZE_M,
        "random_state": RANDOM_STATE,
    })
    if report["input_rows"] - report["duplicate_rows_dropped"] != report["unique_rows"]:
        raise RuntimeError("Row accounting failed")

    os.replace(unique_tmp, args.unique_output)
    os.replace(split_tmp, args.split_output)
    report_path = args.split_output.with_suffix(".validation.json")
    report_tmp = report_path.with_name(report_path.name + ".tmp")
    report_tmp.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    os.replace(report_tmp, report_path)

    print(json.dumps({k: v for k, v in report.items() if k != "duplicate_resolution"}, indent=2))
    print(f"Saved unique stands to {args.unique_output}")
    print(f"Saved split stands to {args.split_output}")
    print(f"Saved validation report to {report_path}")


if __name__ == "__main__":
    main()
