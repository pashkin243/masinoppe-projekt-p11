# Sentinel-2 download from AWS (`scripts/download_sentinel2_aws.py`)

Per-stand 10-day Sentinel-2 L2A statistics for 2025, read directly from the
public Cloud-Optimised GeoTIFFs in the Element84 Earth Search catalogue
(`sentinel-2-c1-l2a`). No CDSE account or quota is involved.

## What is computed

For every stand and every 10-day window of 2025 (`2025-01-01`–`2025-01-11`, …,
last window `2025-12-27`–`2025-12-31`, end exclusive):

1. Candidate scenes: catalogue items with scene cloud cover ≤ 30 % whose
   footprint touches the stand.
2. Mosaic: newest scene first; each 10 m cell takes the first scene with data,
   stopping once every cell of the stand is filled (Sentinel Hub "most recent"
   behaviour).
3. Mask: a cell is used only if its SCL class is 4, 5 or 6 (vegetation, bare
   soil, water).
4. Grid: 10 m cells in EPSG:32635 over the stand's bounding box; a cell belongs
   to the stand if any of its 8×8 sub-cell centres lies inside the polygon.
   Pixel values are taken by nearest neighbour.
5. Output per window: mean and median of B2, B3, B4, B5, B6, B7, B8, B8A, B11,
   B12 (reflectance, offset and scale applied, negatives clipped to 0) and
   NDVI, NDRE (B8/B5), NDMI, NBR, EVI, CIRE.

Output columns (same as the earlier Statistical API scripts):
`id, date_from, date_to, {band/index}_mean, {band/index}_median, target, split, subregion`.
IDs are written float-like (`11038209.0`). Windows without any candidate scene
produce no row (typically 14–29 rows per stand per year).

## Requirements

Python 3.14 venv (see `setup.MD`) with: `geopandas`, `pyogrio`, `shapely`,
`pyproj`, `rasterio`, `numpy`, `pandas`, `requests`. Verified versions:
geopandas 1.1.4, pyogrio 0.13.0, shapely 2.1.2, pyproj 3.8.0, rasterio 1.5.0,
numpy 2.4.4, pandas 3.0.3, requests 2.34.0. Internet access to
`earth-search.aws.element84.com` and `sentinel-cogs.s3.us-west-2.amazonaws.com`.

## Running

From the repository root:

```bash
python scripts/download_sentinel2_aws.py \
  --gpkg <stands.gpkg> \
  --coverage-file data/intermediate/sentinel2_10day_timeseries_coverage.csv \
  --next 40000 --workers 6 \
  --output-dir aws_fast_2025_<name>
```

| Option | Meaning |
| --- | --- |
| `--gpkg` | Stand polygons (any CRS). Needs the ID column; `target`, `dataset_split`, `subregion` are copied if present. |
| `--id-col` | ID column, default `id_left` (`final_split_clean.gpkg`). Use `id` for `Metsaregister_2022_valid_unique.gpkg`. |
| `--coverage-file` | Team coverage log (`id,covered_from,covered_to`). Stands already covered for the whole year are skipped. The file is only read. |
| `--next` | How many uncovered stands to select (densest cells first). Use a value large enough that there are at least as many groups as workers. |
| `--workers` | Parallel groups (processes). 6 was best on a home connection; more only helps while the network is not saturated. |
| `--cell-metres` | Grouping cell, default 20 000. Images are stored in ~10 km blocks, so large cells waste less download. |
| `--group-size` | Optional cap on stands per group (default: whole cell). |
| `--subregion` | Only stands of this subregion (needs a `subregion` column). |
| `--max-groups-this-run` | Process at most N groups now. `0` only rebuilds the output CSVs from finished groups. |
| `--max-windows-per-group` | Checkpoint test only. |
| `--legacy-reproject` | Old per-stand rasterio reprojection; slower, for comparison only. |

Measured speed: ~13 000 stands/hour with 6 workers and 20 km cells
(~7 000/hour with 5 km cells, ~1 000/hour with the first version).

## Output folder

| File | Content |
| --- | --- |
| `run.json` | Settings and the selected groups. A rerun with different settings is refused. |
| `catalog.json`, `catalog_meta.json` | Scene catalogue for all selected stands, with checksum. |
| `coverage_input.csv` | Copy of the coverage file the run started from. |
| `groups/<cell>/<date>.json` | Checkpoint per group and window. |
| `groups/<cell>/done.json` | Group finished (stands, rows, reads, seconds). |
| `sentinel2_aws_fast.csv` | Measurements of all finished groups. |
| `sentinel2_10day_timeseries_coverage.csv` | `coverage_input.csv` plus the finished stands. |
| `progress.json` | Counts and stands/hour of the current session. |

## Stopping, resuming, finishing

* Stop any time with Ctrl+C; finished windows and groups are kept.
* Resume with exactly the same command. The run fingerprints the coverage file
  it started from; if `data/intermediate/...coverage.csv` has changed since,
  resume with `--coverage-file <output-dir>/coverage_input.csv` instead
  (error: "Existing output folder has different source inputs or settings").
* After an interrupted run, build the output CSVs from finished groups without
  downloading: same command plus `--max-groups-this-run 0`.
* A failed band read (e.g. a truncated download after the PC slept) is retried
  5 times with a fresh connection. If it still fails, only that group stops:
  its error is written to `groups/<cell>/failed.json`, the other groups carry
  on, and the run ends with a message to rerun. Rerunning the same command
  continues the failed group from its last finished window.
* Keep the PC awake during long runs (`powercfg /change standby-timeout-ac 0`
  in an administrator PowerShell). After a sleep, a worker can hang on a dead
  connection; if one group stops writing window files while others continue,
  press Ctrl+C once the others are done and rerun the same command.

## Team workflow

1. `git pull` before starting, so the run starts from the latest coverage.
2. Run the download in a new `aws_fast_*` folder (ignored by git).
3. When finished: copy `<output-dir>/sentinel2_10day_timeseries_coverage.csv`
   over `data/intermediate/sentinel2_10day_timeseries_coverage.csv`, commit and
   push it. Only do this once the measurements CSV is saved; teammates' runs
   will skip those stands.
4. Share `<output-dir>/sentinel2_aws_fast.csv` via `merge_inputs/<name>/` and
   `scripts/merge_sentinel2.py` (see `MERGING_SENTINEL2.md`).
5. On a coverage merge conflict keep the rows of both sides; several rows per
   ID are allowed.

## Checks done

* 50-stand test (40 stands in one cell, 10 westernmost stands that use UTM
  zone 34 scenes): the current script, its `--legacy-reproject` mode and the
  first AWS version produced the same 1 020 rows, maximum difference 0.0,
  identical missing values and identical coverage.

## Known limitations

* Year is fixed to 2025.
* 31 December is never requested (half-open last window), kept for
  consistency with the stands already downloaded.
