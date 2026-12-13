# Metsaregister 2022: validation, auxiliary features and model results

This folder covers all 703,502 Metsaregister stands inventoried in 2022 or later. The work follows on from [METSAREGISTER_2022_PIPELINE.md](../../METSAREGISTER_2022_PIPELINE.md), which builds the stand list and downloads the Sentinel-2 data.

| Step | Script | Results here | Large outputs (not in git) |
|---|---|---|---|
| 1. Validate the Sentinel-2 download | `scripts/validate_sentinel2_download.py` | [sentinel2_download_validation_summary.csv](sentinel2_download_validation_summary.csv), [sentinel2_download_validation_files.csv](sentinel2_download_validation_files.csv) | `outputs/metsaregister_2022/sentinel2_download_validation.csv` (one row per stand, 250 MB) |
| 2. Elevation, canopy height and soil per stand | `scripts/prepare_stand_aux_features_2022.py`, `scripts/validate_stand_aux_features_2022.py` | [aux_features.md](aux_features.md), [aux_features_validation.csv](aux_features_validation.csv) | — (the feature tables are in `data/intermediate/`, see below) |
| 3. Best models on all stands | `scripts/predict_2022_best_models.py` (with `--aux` for step 2's features), `scripts/compare_aux_vs_s2_2022.py` | [best_models_report.md](best_models_report.md), [best_models/](best_models/) | `outputs/metsaregister_2022/s2_predictions.csv`, `aux_predictions.csv` (one row per stand, 150 MB each) |

| 4. Shared labels, robust features, Transformer, ensemble | `scripts/export_labels_2022.py`, `scripts/prepare_metsaregister_2022_features_v2.py`, `scripts/train_transformer_2022.py`, `scripts/evaluate_2022_models.py`, `scripts/robustness_2022.py` | [models_2022_report.md](models_2022_report.md), `best_models/cls6_*`, `cls7_*`, `fe*_*`, `tf*_run.json`, `robustness_*` | `outputs/metsaregister_2022/tf6*_predictions.parquet`, `cls6_ensemble_predictions.parquet` |

**Best model so far:** the average of six Transformers, on six classes without MUU. It gets the dominant species right for **79.4 % of test stands** (95 % CI 79.1–79.6 %), against 72.6 % for XGBoost with the same inputs. Its composition error is 22.1 pp. See [models_2022_report.md](models_2022_report.md).

## Data files

| File | In git | Content |
|---|---|---|
| `data/intermediate/metsaregister_2022_stand_height_features.parquet` | yes (37 MB) | Elevation and canopy height per stand |
| `data/intermediate/metsaregister_2022_stand_soil_features.parquet` | yes (18 MB) | Soil type and topsoil texture per stand |
| `data/intermediate/metsaregister_2022_labels.parquet` | yes (8 MB) | Shared labels (7- and 6-class dominant species, composition) and train/val/test split; every model should use it |
| `data/processed/metsaregister_2022_features_v2.parquet` | no (1.1 GB) | Feature table from step 4 |
| `data/intermediate/metsaregister_2022_sentinel2_split.parquet` | no (2.5 GB) | Sentinel-2 10-day statistics per stand, built by step 0 |
| `outputs/metsaregister_2022/*` | no | Per-stand validation and predictions. Re-run the scripts to regenerate them. |

Steps 1–3 also read the stand GeoPackages and the composition CSV from the TreeSpecies checkout. Step 2 also needs the source rasters and the soil map listed in [aux_features.md](aux_features.md).

## Export the feature table

Place the merged Sentinel-2 Parquet from [the download pipeline](../../METSAREGISTER_2022_PIPELINE.md#6-sharing-the-result)
at `data/intermediate/metsaregister_2022_sentinel2_split.parquet`, then run
from the repository root.

```bash
python scripts/prepare_metsaregister_2022_features.py
```

All three inputs are required. The script combines Sentinel-2, elevation and
canopy height, and soil by stand ID. It writes one row per stand to
`data/processed/metsaregister_2022_features.parquet`. The output includes the
original 10-day measurements, separate seasonal means for NDVI, NDMI and NBR,
canopy structure features and one-hot encoded soil type.

The start month assigns each window to a season. Missing windows are skipped,
and a season with no observations stays missing. The winter mean uses January,
February and December of the same calendar year. Use `id` to join the output
to labels and split assignments.

## Headline results

**Sentinel-2 download: 0 failures.**
- Every stand has data, and no stand or 10-day window was downloaded twice.
- The merged Parquet matches the source CSVs.
- All warnings are expected:
  - Windows are missing because the downloader keeps only scenes with ≤ 30 % cloud. A stand has 8–27 usable windows, median 17.
  - 20 % of rows have no cloud-free pixels.
  - 10,794 stands appear in several download files, always with identical values.
  - The reused team runs contain 1,717 extra stands, which the merge drops.

**Auxiliary features: 0 failures.**
- Elevation and soil match the team's 86k-stand tables.
- Canopy height correlates at r = 0.98 with the old TreeSpecies canopy raster.

**Models (test set, 111,484 stands).** Arrows show Sentinel-2 only → with canopy height, elevation and soil.

| Stands | EXP038 accuracy | EXP076 composition error |
|---|---:|---:|
| All | 67.7 → 68.9 % | 31.3 → 30.1 pp |
| Single-species (≥ 80 % one species) | 80.5 → 82.0 % | 33.0 → 31.6 pp |
| Mixed | 57.1 → 58.2 % | 29.8 → 28.8 pp |
| Old benchmark population (S1–4, ≥ 1 ha, ≥ 80 %) | 87.0 → 88.4 % | 25.0 → 23.9 pp |

The earlier benchmark (83.4 %) looked better than the all-stands score only because it tested on single-species stands of at least 1 ha. On that same population, the 2022 models score higher.
