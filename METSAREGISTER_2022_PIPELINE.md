# Metsaregister 2022+ stands → Sentinel-2 dataset

Builds a Sentinel-2 training set from all Metsaregister stands inventoried on
or after 2022-01-01 whose main layer composition is complete. No minimum-area
or species-purity filter is applied.

```text
1 download_metsaregister_eraldis_element.py   → Metsaregister_Eraldise_Koosseisud.csv
2 download_metsaregister_valid_eraldis.py     → Metsaregister_Eraldised_2022_valid_polygons.csv
3 build_metsaregister_sentinel2_splits.py     → Metsaregister_2022_valid_unique.gpkg
                                                Metsaregister_2022_valid_split.gpkg (+ .validation.json)
4 download_sentinel2_aws.py (unique.gpkg)     → aws_metsaregister_2022/sentinel2_aws_fast.csv
5 merge_sentinel2_stats_to_split.py           → metsaregister_2022_sentinel2_split.csv
```

Requirements: the Python 3.14 venv from `setup.MD` with `pandas`, `numpy`,
`requests`, `pyyaml`, `geopandas`, `pyogrio`, `shapely`, `pyproj`,
`scikit-learn` and (step 4) `rasterio`. Verified: pandas 3.0.3, numpy 2.4.4,
geopandas 1.1.4, pyogrio 0.13.0, shapely 2.1.2, pyproj 3.8.0,
scikit-learn 1.9.0, rasterio 1.5.0. All paths below are relative to the
repository root (`configs/paths.yaml`).

## Data files

None of the data files are in git (too large). Current copies are in the
TreeSpecies project (`C:\Users\ADMIN\Documents\GitHub\TreeSpecies\data\...`);
either pass those paths explicitly or copy them into this repository's
`data/intermediate` and `data/processed`, or rebuild them with steps 1–3.

| File | Size | Rows |
| --- | --- | --- |
| `data/intermediate/Metsaregister_Eraldise_Koosseisud.csv` | ~480 MB | composition records |
| `data/intermediate/Metsaregister_Eraldised_2022_valid_polygons.csv` | 472 MB | 703 525 (703 502 IDs) |
| `data/processed/Metsaregister_2022_valid_unique.gpkg` | ~440 MB | 703 502 |
| `data/processed/Metsaregister_2022_valid_split.gpkg` | ~0.5 GB | one row per stand in a subregion |
| `data/raw/Subregions/Subregion1..8.shp` | small | in git |

## 1. Composition records

```bash
python scripts/download_metsaregister_eraldis_element.py
```

Downloads layer `1` and `-` composition rows (`eraldis_id, rinne_kood,
puuliik_kood, osakaal, …`) from the Metsaregister WFS
(`gsavalik.envir.ee/geoserver/metsaregister/wfs`). `--all-rindes` downloads
all layers. Resumable via the `.state.json` file next to the output.

## 2. Valid 2022+ polygons

```bash
python scripts/download_metsaregister_valid_eraldis.py
```

* WFS filter `invent_kp >= '2022-01-01T00:00:00Z'` (`--cql-filter`).
* Keeps a stand when its layer `1` or layer `-` shares sum to exactly 100 %
  (from the step 1 file, `--composition`).
* Geometry requested in EPSG:3301, stored as compact GeoJSON in the
  `geometry` column.
* Resumable (`.csv.tmp` + `.state.json`), 429 `Retry-After` (ms) and 5xx
  backoff; an existing output is never overwritten.

Result of the 2026-11 run: 703 525 rows, 703 502 unique IDs (23 IDs twice).

## 3. Unique and split GeoPackages

```bash
python scripts/build_metsaregister_sentinel2_splits.py --overwrite
# or with explicit paths:
python scripts/build_metsaregister_sentinel2_splits.py \
  --input <...>/Metsaregister_Eraldised_2022_valid_polygons.csv \
  --unique-output <...>/Metsaregister_2022_valid_unique.gpkg \
  --split-output <...>/Metsaregister_2022_valid_split.gpkg
```

Streams the CSV (attributes in memory, geometry in 20 000-row chunks).

* **Duplicates:** per ID the row with the newest numeric `versioon`, then the
  highest `sys_id`, is kept (all 23 duplicate IDs were old/new version pairs).
* **Unique GeoPackage** (layer `Metsaregister_2022_valid_unique`): one row per
  stand ID, MultiPolygon, EPSG:3301. This is the Sentinel-2 request input.
* **Subregion assignment** (`--assignment single`, default): each stand
  intersecting `data/raw/Subregion*.shp` gets ONE subregion — the one
  containing its centroid; if several overlapping subregions or none contain
  the centroid, the intersecting subregion whose centre is nearest the stand
  centroid. The subregion rectangles overlap (with `--assignment all`,
  145 184 stands fell into 2–4 subregions and 69 851 of them got different
  splits in different subregions, which leaks between train and test when
  subregions are pooled). Stands outside all subregions (159) are only in the
  unique GeoPackage.
* **Split** (same method as the original `split.py`, run separately per
  subregion): groups = 5 km grid cells of the stand centroids;
  `GroupShuffleSplit(test_size=0.3, random_state=42)` → train / temp, then
  `GroupShuffleSplit(test_size=0.5, random_state=42)` on temp → val / test.
  No grid cell is shared between splits of a subregion.
* **Split GeoPackage** (layer `Metsaregister_2022_valid_split`): unique
  attributes + `subregion` + `dataset_split`.
* **Atomic output:** both files are written as `*.tmp.gpkg`, re-read and
  validated (CRS EPSG:3301, MultiPolygon, row counts, unique IDs, selected
  `versioon`/`sys_id`, assignments, no shared grid cells), then renamed.
  Existing outputs are only replaced with `--overwrite`.
* **Report:** `Metsaregister_2022_valid_split.validation.json` — counts per
  subregion and split, duplicate decisions, how overlaps were resolved.

## 4. Sentinel-2 statistics (once per stand)

Download from the unique GeoPackage, never from the split one, so no stand is
requested twice. Use the team coverage file: 81 416 of the 2022 stands are
also in `final_split_clean.gpkg` with identical geometry (checked: same
bounds and area for all of them), so their existing downloads are reused and
only the remaining ~622 000 stands are requested.

```bash
python scripts/download_sentinel2_aws.py \
  --gpkg <...>/Metsaregister_2022_valid_unique.gpkg --id-col id \
  --coverage-file data/intermediate/sentinel2_10day_timeseries_coverage.csv \
  --next 800000 --workers 6 --output-dir aws_metsaregister_2022
```

About 48 h at ~13 000 stands/hour; stop and resume freely. See
`SENTINEL2_AWS_DOWNLOAD.md` for options, resuming and the coverage workflow.

## 5. Statistics onto the split

All statistics should come from the same (AWS) method. The 2026-11 run did
this: after step 4, the 52 872 reused stands whose measurements only existed
in older CDSE Statistical API team files were re-downloaded with AWS (~1 h),
using a coverage file that lists only AWS-downloaded stands:

```bash
python scripts/download_sentinel2_aws.py \
  --gpkg <...>/Metsaregister_2022_valid_unique.gpkg --id-col id \
  --coverage-file data/intermediate/coverage_aws_downloads_only.csv \
  --next 100000 --workers 6 --output-dir aws_metsaregister_2022_reused
```

Then merge all AWS outputs onto the split:

```bash
python scripts/merge_sentinel2_stats_to_split.py \
  --split <...>/Metsaregister_2022_valid_split.gpkg \
  --stats aws_metsaregister_2022/sentinel2_aws_fast.csv \
          aws_metsaregister_2022_reused/sentinel2_aws_fast.csv \
          aws_fast_2025_v2/sentinel2_aws_fast.csv \
          aws_fast_2025_v3/sentinel2_aws_fast.csv \
          aws_fast_2025_v4/sentinel2_aws_fast.csv \
  --output data/intermediate/metsaregister_2022_sentinel2_split.csv
```

* Several `--stats` files are allowed. A stand found in an earlier file is
  skipped in later files.
* IDs `11038209.0` and `11038209` are treated as the same stand.
* The download files' `target`, `split` and `subregion` columns are dropped;
  `split` and `subregion` are filled from the split GeoPackage; output is
  written atomically and prints how many split stands have no statistics.

## 6. Sharing the result

The merged CSV is several GB, too large for git. Convert it to Parquet
(zstd-compressed, same values, typically a fraction of the CSV size) and share
it through a cloud drive link:

```bash
python scripts/csv_to_parquet.py data/intermediate/metsaregister_2022_sentinel2_split.csv
```

Read it with `pandas.read_parquet(path)` (needs `pyarrow`).

## Run log (2026-11-27)

* 622 086 new stands downloaded in ~9 h (161 groups of 20 km cells, ~71 000
  stands/hour — dense cells share most image reads), 13 506 025 rows,
  18–29 rows per stand, 20 % of rows without valid pixels (cloud/snow).
* The other 81 416 stands were already downloaded for `final_split_clean`:
  28 544 in the AWS runs v2–v4, 52 872 re-downloaded with AWS
  (`aws_metsaregister_2022_reused`, 1 164 231 rows).
* Merge result: 15 278 820 rows, 703 343 stands, 0 split stands without
  statistics. Skipped as expected: 159 stands outside all subregions,
  1 717 v2–v4 stands not in the 2022 set, and 254 726 rows of stands that
  were downloaded twice in v2–v4 (verified identical).

