"""Attach per-stand Sentinel-2 statistics to the replicated subregion split.

Sentinel-2 is queried once per stand from
``Metsaregister_2022_valid_unique.gpkg``. This script copies those statistics
onto every (id, subregion) row of ``Metsaregister_2022_valid_split.gpkg``, so
stands that intersect several subregions are not downloaded twice.

Several statistics CSVs can be given (e.g. the team's merged CSV plus new
runs). A stand found in an earlier file is skipped in later files, so stands
downloaded before are reused rather than duplicated. IDs such as ``11871445.0``
(written by ``download_sentinel2_aws.py``) are matched to ``11871445``.

The statistics CSVs are streamed in chunks; ``split`` and ``subregion`` columns
(as produced by ``parse_stats``) are filled from the split GeoPackage. Output
is written to ``*.tmp.csv`` and renamed when complete.
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS


SPLIT_INPUT = PATHS.processed / "Metsaregister_2022_valid_split.gpkg"
SPLIT_LAYER = "Metsaregister_2022_valid_split"
CHUNKSIZE = 500_000


def normalise_ids(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", type=Path, nargs="+", required=True,
                        help="One or more per-ID statistics CSVs; earlier files take precedence")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=SPLIT_INPUT)
    parser.add_argument("--chunksize", type=int, default=CHUNKSIZE)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; choose a new output path")
    for path in args.stats:
        if not path.is_file():
            raise FileNotFoundError(path)

    split = pyogrio.read_dataframe(
        args.split, layer=SPLIT_LAYER, columns=["id", "subregion", "dataset_split"], read_geometry=False
    ).rename(columns={"dataset_split": "split"})
    split["id"] = normalise_ids(split["id"])
    if split.duplicated(["id", "subregion"]).any():
        raise ValueError("Split GeoPackage repeats an (id, subregion) pair")
    split_ids = set(split["id"].unique())

    temporary = args.output.with_name(args.output.stem + ".tmp" + args.output.suffix)
    temporary.unlink(missing_ok=True)
    earlier_ids, rows_in, rows_out, skipped_rows, header = set(), 0, 0, 0, True
    for path in args.stats:
        file_ids = set()
        for chunk in pd.read_csv(path, dtype={"id": "string"}, encoding="utf-8-sig", chunksize=args.chunksize):
            rows_in += len(chunk)
            chunk["id"] = normalise_ids(chunk["id"])
            repeated = chunk["id"].isin(earlier_ids)
            skipped_rows += int(repeated.sum())
            # target/split/subregion in download files belong to their old input; split and subregion come from the GeoPackage.
            chunk = chunk[~repeated].drop(columns=["target", "split", "subregion"], errors="ignore")
            file_ids.update(chunk["id"].dropna().unique())
            merged = chunk.merge(split, on="id", how="inner", validate="many_to_many")
            merged.to_csv(temporary, mode="w" if header else "a", header=header, index=False, encoding="utf-8")
            header = False
            rows_out += len(merged)
        used = len(file_ids & split_ids)
        print(f"{path}: {len(file_ids)} new IDs, {used} of them in the split")
        earlier_ids |= file_ids
    if header:
        raise ValueError("Statistics CSVs are empty")

    missing = split_ids - earlier_ids
    os.replace(temporary, args.output)
    print(f"Statistics rows read: {rows_in}; rows skipped as already taken from an earlier file: {skipped_rows}")
    print(f"Split rows: {len(split)}; split IDs: {len(split_ids)}; split IDs without statistics: {len(missing)}")
    print(f"Merged rows written: {rows_out} -> {args.output}")
    if missing:
        print("First IDs without statistics:", sorted(missing)[:20])


if __name__ == "__main__":
    main()
