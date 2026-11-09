import os
import sys
import time
from pathlib import Path
import geopandas as gpd
import pandas as pd

from sentinelhub import (
    DataCollection,
    Geometry,
    CRS
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sentinel_api.auth import get_config, check_token, load_env_file
from src.sentinel_api.statistical_client import (
    apply_filters,
    request_with_retry,
    parse_stats,
    NoCredentialsLeft
)
from src.paths import PATHS

# =========================================================
# INPUT / OUTPUT
# =========================================================

INPUT = str(PATHS.processed / "final_split_clean.gpkg")
OUTPUT = str(PATHS.intermediate / "sentinel2_10day_timeseries.csv")

FAILED_LOG = str(PATHS.intermediate / "failed_ids.txt")
COVERAGE_FILE = OUTPUT.replace(".csv", "_coverage.csv")
# Range the EXISTING csv was downloaded with. Used once, only if the coverage file doesn't exist yet.
BOOTSTRAP_RANGE = ("2025-01-01", "2025-04-30")

ID_COL = "id_left"

# Filter if desired
SELECT_SUBREGION = None#"Subregion2"   # e.g. "Subregion2" or None
SELECT_SPLIT = None#"test"            # e.g. "train", "val", "test" or None

# =========================================================
# TIME RANGE
# =========================================================

START = "2025-01-01"
END   = "2025-12-31"
AGGREGATION_INTERVAL = "P10D"   # 10-day windows; e.g. "P1D" daily, "P5D", "P1M"
INTERVAL_DAYS = 10            # must match AGGREGATION_INTERVAL (P1D -> 1, P10D -> 10)
DATE_COL = "date_from"    # ASSUMPTION: name of the date column that parse_stats writes

# =========================================================
# API / DOWNLOAD CONFIG
# =========================================================

MAX_RETRIES = 12
SLEEP_BETWEEN_REQUESTS = 0.2

DEBUG = False  
DEBUG_N_PER_SPLIT = 1

SAVE_EVERY_N_STANDS = 10

# =========================================================
# AUTHENTICATION - from .env file (see .env.example)
# =========================================================

load_env_file()

DIRECT_CLIENT_ID = os.environ.get("CDSE_CLIENT_ID")
DIRECT_CLIENT_SECRET = os.environ.get("CDSE_CLIENT_SECRET")

if not DIRECT_CLIENT_ID or not DIRECT_CLIENT_SECRET:
    raise RuntimeError(
        "CDSE_CLIENT_ID / CDSE_CLIENT_SECRET are missing. Create a .env file "
        "at the repo root (see .env.example) or set them as environment variables."
    )

SH_BASE_URL = "https://sh.dataspace.copernicus.eu"
SH_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_S2L2A = DataCollection.SENTINEL2_L2A.define_from(
    name="s2l2a_cdse",
    service_url=SH_BASE_URL
)

# =========================================================
# EVALSCRIPT
# =========================================================

EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{
      bands: ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12", "SCL", "dataMask"],
      units: ["REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE",
              "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE",
              "DN", "DN"]
    }],
    output: [
      { id: "bands", bands: 10, sampleType: "FLOAT32" },
      { id: "indices", bands: 6, sampleType: "FLOAT32" },
      { id: "dataMask", bands: 1, sampleType: "UINT8" }
    ]
  };
}

function evaluatePixel(sample) {
  let good = sample.dataMask == 1 && (sample.SCL == 4 || sample.SCL == 5 || sample.SCL == 6);

  let ndvi = (sample.B08 - sample.B04) / (sample.B08 + sample.B04 + 1e-6);
  let ndre = (sample.B08 - sample.B05) / (sample.B08 + sample.B05 + 1e-6);
  let ndmi = (sample.B08 - sample.B11) / (sample.B08 + sample.B11 + 1e-6);
  let nbr  = (sample.B08 - sample.B12) / (sample.B08 + sample.B12 + 1e-6);

  let evi = 2.5 * ((sample.B08 - sample.B04) / (sample.B08 + 6.0 * sample.B04 - 7.5 * sample.B02 + 1.0 + 1e-6));
  let cire = (sample.B08 / (sample.B05 + 1e-6)) - 1.0;

  if (good) {
    return {
      bands: [
        sample.B02, sample.B03, sample.B04, sample.B05, sample.B06,
        sample.B07, sample.B08, sample.B8A, sample.B11, sample.B12
      ],
      indices: [ndvi, ndre, ndmi, nbr, evi, cire],
      dataMask: [1]
    };
  } else {
    return {
      bands: [NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
      indices: [NaN, NaN, NaN, NaN, NaN, NaN],
      dataMask: [0]
    };
  }
}
"""

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def load_processed_ids(output_csv, id_col="id"):
    if not os.path.exists(output_csv):
        return set()

    try:
        df_existing = pd.read_csv(output_csv, usecols=[id_col])
        processed_ids = set(df_existing[id_col].dropna().astype(str).unique())
        print(f"Found {len(processed_ids)} already-processed IDs in the existing CSV.")
        return processed_ids
    except Exception as e:
        print(f"Could not read the existing CSV: {e}")
        return set()

def write_results(df_part, output_path, first_write):    # helpers, below load_processed_ids
    if df_part.empty:
        return

    mode = "w" if first_write else "a"
    header = first_write

    df_part.to_csv(
        output_path,
        mode=mode,
        header=header,
        index=False,
        encoding="utf-8-sig"
    )

def to_date_str(value):
    """Normalize any date-like value to 'YYYY-MM-DD' for comparisons."""
    return pd.to_datetime(value, utc=True).strftime("%Y-%m-%d")


def load_existing(output_csv, id_col="id", date_col=DATE_COL):
    """Return ({id: (min_date, max_date)}, {(id, date_str), ...}) from the existing CSV."""
    if not os.path.exists(output_csv):
        return {}, set()

    try:
        df = pd.read_csv(output_csv, usecols=[id_col, date_col])
    except Exception as e:
        raise RuntimeError(
            f"Could not read existing output ({e}). Stopping so it is not overwritten."
        )

    df[id_col] = df[id_col].astype(str)
    df[date_col] = pd.to_datetime(df[date_col], utc=True).dt.tz_convert(None).dt.normalize()

    keys = set(zip(df[id_col], df[date_col].dt.strftime("%Y-%m-%d")))
    agg = df.groupby(id_col)[date_col].agg(["min", "max"])
    bounds = {idx: (r["min"], r["max"]) for idx, r in agg.iterrows()}
    return bounds, keys


def compute_windows(row_id_str, bounds, start, end):
    """Return the (start, end) windows still missing for this ID."""
    if row_id_str not in bounds:
        return [(start, end)]

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    lo, hi = bounds[row_id_str]
    windows = []

    if start_ts < lo:                                   # earlier part is missing
        windows.append((start, (lo - pd.Timedelta(days=1)).strftime("%Y-%m-%d")))

    after = hi + pd.Timedelta(days=INTERVAL_DAYS)
    if after <= end_ts:                                 # later part is missing
        windows.append((after.strftime("%Y-%m-%d"), end))

    return windows
def load_coverage(coverage_file, existing_ids, bootstrap_range):
    """Return {id: (covered_from, covered_to)} as Timestamps."""
    if os.path.exists(coverage_file):
        df = pd.read_csv(coverage_file, dtype={"id": str})
        df["covered_from"] = pd.to_datetime(df["covered_from"])
        df["covered_to"] = pd.to_datetime(df["covered_to"])
        agg = df.groupby("id").agg(lo=("covered_from", "min"), hi=("covered_to", "max"))
        return {i: (r["lo"], r["hi"]) for i, r in agg.iterrows()}

    if existing_ids and bootstrap_range:
        entries = [(i, bootstrap_range[0], bootstrap_range[1]) for i in existing_ids]
        write_coverage(entries, coverage_file)
        print(f"Bootstrapped coverage for {len(entries)} IDs with {bootstrap_range}")
        lo, hi = pd.Timestamp(bootstrap_range[0]), pd.Timestamp(bootstrap_range[1])
        return {i: (lo, hi) for i in existing_ids}

    return {}


def write_coverage(entries, coverage_file):
    """entries: list of (id, covered_from, covered_to) strings. Appends."""
    if not entries:
        return
    new_file = not os.path.exists(coverage_file)
    pd.DataFrame(entries, columns=["id", "covered_from", "covered_to"]).to_csv(
        coverage_file, mode="a", header=new_file, index=False
    )


def compute_windows(row_id_str, coverage, start, end):
    """Return the (start, end) windows not yet requested for this ID."""
    if row_id_str not in coverage:
        return [(start, end)]

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    lo, hi = coverage[row_id_str]
    windows = []

    if start_ts < lo:
        windows.append((start, (lo - pd.Timedelta(days=1)).strftime("%Y-%m-%d")))
    if end_ts > hi:
        windows.append(((hi + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), end))

    return windows
# =========================================================
# MAIN
# =========================================================

def main():
    run_ts = time.strftime("%Y-%m-%d %H:%M:%S")

    gdf = gpd.read_file(INPUT)

    print("Columns:")
    print(gdf.columns.tolist())
    print("Input CRS:", gdf.crs)
    print("Bounds before reprojection:", gdf.total_bounds)

    if ID_COL not in gdf.columns:
        raise ValueError(f"Missing ID column: {ID_COL}")

    gdf = gdf.rename(columns={ID_COL: "id"})
    gdf = apply_filters(gdf, SELECT_SUBREGION, SELECT_SPLIT)

    if gdf.empty:
        raise ValueError("No objects left after filtering.")

    print("\nTotal objects:", len(gdf))

    if DEBUG:
        if "dataset_split" in gdf.columns:
            groups = []
            for _, part in gdf.groupby("dataset_split"):
                n = min(DEBUG_N_PER_SPLIT, len(part))
                groups.append(part.sample(n=n, random_state=42))
            gdf = pd.concat(groups, ignore_index=True)
        else:
            gdf = gdf.sample(n=min(DEBUG_N_PER_SPLIT, len(gdf)), random_state=42)
        print("\nDEBUG objects:", len(gdf))

    if gdf.crs is None:
        raise RuntimeError("Input file has no CRS.")

    if gdf.crs != "EPSG:32635":
        gdf = gdf.to_crs(32635)

    print("CRS after reprojection:", gdf.crs)
    print("Bounds after reprojection:", gdf.total_bounds)

    # One read of the CSV: duplicate keys + IDs (for the one-time coverage bootstrap)
    if DEBUG:
        existing_keys = set()
        coverage = {}
        print("Debug mode: terminal output only; no results, coverage, or log files.")
    else:
        bounds, existing_keys = load_existing(OUTPUT, id_col="id", date_col=DATE_COL)
        coverage = load_coverage(COVERAGE_FILE, set(bounds), BOOTSTRAP_RANGE)
    first_write = not os.path.exists(OUTPUT)
    print(f"Existing rows: {len(existing_keys)} | IDs with coverage: {len(coverage)}")

    config = get_config(DIRECT_CLIENT_ID, DIRECT_CLIENT_SECRET, SH_BASE_URL, SH_TOKEN_URL)
    check_token(config)

    results_buffer = []
    coverage_buffer = []        # (id, covered_from, covered_to), flushed together with the rows
    failed = []

    processed_count = 0
    skipped_count = 0
    ids_since_save = 0
    total_objects = len(gdf)

    stop_run = False

    def flush():
        nonlocal results_buffer, coverage_buffer, first_write, ids_since_save
        if DEBUG:
            return
        if results_buffer:
            write_results(pd.DataFrame(results_buffer), OUTPUT, first_write)
            first_write = False
        write_coverage(coverage_buffer, COVERAGE_FILE)   # after the rows, so coverage never gets ahead of data
        results_buffer = []
        coverage_buffer = []
        ids_since_save = 0

    for i, row in enumerate(gdf.itertuples(index=False), start=1):
        row = row._asdict()
        row_id = row["id"]
        row_id_str = str(row_id)

        windows = compute_windows(row_id_str, coverage, START, END)

        
        if not windows:
            skipped_count += 1
            # too much output, so comment out for now
            #print(f"Skip fully covered ({skipped_count}): {row_id}")
            #print(row_id_str, end="  ")
            continue

        id_ok = True
        id_new_rows = 0

        for (w_start, w_end) in windows:
            try:
                geom = Geometry(row["geometry"], CRS.UTM_35N)

                data, config = request_with_retry(
                    row_id, geom, config,
                    EVALSCRIPT, (w_start, w_end), AGGREGATION_INTERVAL, CDSE_S2L2A,
                    refresh_config_fn=lambda: get_config(DIRECT_CLIENT_ID, DIRECT_CLIENT_SECRET, SH_BASE_URL, SH_TOKEN_URL),
                    max_retries=MAX_RETRIES
                )

                if DEBUG and data:
                    print("geometryPixelCount:", data[0].get("geometryPixelCount"), flush=True)
                    area_m2 = geom.geometry.area  # UTM 35N uses metres.
                    expected = area_m2 / 100  # 10 x 10 metre pixels.
                    minx, miny, maxx, maxy = geom.geometry.bounds
                    bbox_expected = ((maxx - minx) / 10) * ((maxy - miny) / 10)
                    for interval in data[0].get("data", []):
                        outputs = interval.get("outputs", {})
                        if "bands" not in outputs:
                            continue
                        stats = outputs["bands"]["bands"]["B0"]["stats"]
                        total = stats["sampleCount"]
                        excluded = stats["noDataCount"]
                        print(
                            "Bounding-box expected pixels:", bbox_expected,
                            "sampleCount:", total,
                            flush=True,
                        )
                        print(
                            f"ID={row_id} | {interval['interval']['from']} | "
                            f"area={area_m2:.0f} m² | expected≈{expected:.1f} | "
                            f"sampleCount={total} | noDataCount={excluded} | "
                            f"valid={total - excluded}",
                            flush=True,
                        )

                if data is None:
                    id_ok = False
                    failed.append((row_id_str, w_start, w_end, "no data returned"))
                    continue

                if DEBUG:
                    time.sleep(SLEEP_BETWEEN_REQUESTS)
                    continue

                parsed = parse_stats(data, row)

                new_rows = []
                for r in parsed:
                    key = (row_id_str, to_date_str(r[DATE_COL]))
                    if key in existing_keys:
                        continue
                    existing_keys.add(key)
                    new_rows.append(r)

                results_buffer.extend(new_rows)
                id_new_rows += len(new_rows)

                # Successful request, even if it returned 0 rows (fully cloudy)
                coverage_buffer.append((row_id_str, w_start, w_end))
                
            except NoCredentialsLeft:
                print("All credentials exhausted, stopping the run.")
                stop_run = True
                break
            except Exception as e:
                id_ok = False
                failed.append((row_id_str, w_start, w_end, repr(e)))
                print(f"Error {row_id} [{w_start} -> {w_end}]: {e}")

            time.sleep(SLEEP_BETWEEN_REQUESTS)
            
        if stop_run:
            break

        if id_ok:
            processed_count += 1
            print(f"OK {i}/{total_objects}: {row_id} | windows: {len(windows)} | rows added: {id_new_rows}")
        else:
            print(f"FAILED (at least one window) {i}/{total_objects}: {row_id}")

        ids_since_save += 1

        if ids_since_save >= SAVE_EVERY_N_STANDS and (results_buffer or coverage_buffer):
            flush()
            print(f"Intermediate save done: {OUTPUT}")

    flush()

    if failed and not DEBUG:
        with open(FAILED_LOG, "a", encoding="utf-8") as f:
            f.write(f"# run {run_ts} | range {START} -> {END} | interval {AGGREGATION_INTERVAL}\n")
            for fid, ws, we, reason in failed:
                f.write(f"{run_ts}\t{fid}\t{ws}\t{we}\t{reason}\n")
        print(f"Failed entries appended: {FAILED_LOG}")

    print("\nDONE")
    print(f"Fully processed this run: {processed_count}")
    print(f"Skipped (fully covered): {skipped_count}")
    print(f"Failed entries: {len(failed)}")
    if DEBUG:
        print("Debug run complete; no output files written.")
    else:
        print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
