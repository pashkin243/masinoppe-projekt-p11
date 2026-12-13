# masinoppe-projekt-p11

Tree species / stand composition from Sentinel-2 time series for Estonian
forest stands (Metsaregister).

## Documentation

| Document | Content |
| --- | --- |
| [setup.MD](setup.MD) | Python 3.14 venv and requirements |
| [SENTINEL2_AWS_DOWNLOAD.md](SENTINEL2_AWS_DOWNLOAD.md) | Downloading per-stand Sentinel-2 statistics from AWS (`scripts/download_sentinel2_aws.py`), resuming, team coverage workflow |
| [MERGING_SENTINEL2.md](MERGING_SENTINEL2.md) | Combining team members' measurement CSVs |
| [METSAREGISTER_2022_PIPELINE.md](METSAREGISTER_2022_PIPELINE.md) | All 2022+ Metsaregister stands: download, duplicate handling, subregion split, Sentinel-2 download and merge |
| [sentinel2_stand_species_dataset.md](sentinel2_stand_species_dataset.md) | Stand species dataset built from the downloads, PCA inputs, model training |
| [analysis/HANDOFF.md](analysis/HANDOFF.md) | Benchmark reports |
| [analysis/temporal_nn_benchmarks.md](analysis/temporal_nn_benchmarks.md) | Matched CNN, GRU and Transformer benchmarks on the original 2025 stands |
| [analysis/metsaregister_2022/](analysis/metsaregister_2022/README.md) | All 2022+ stands: download validation, elevation/canopy-height/soil features, best models retrained and scored |

`checkpoint.txt` describes the earlier CDSE Statistical API downloader
(`scripts/download_sentinel2_10day_statistical.py`), which has been replaced by
the AWS downloader.

## Scripts

| Script | Purpose |
| --- | --- |
| `scripts/download_sentinel2_aws.py` | Sentinel-2 10-day statistics per stand (2025) |
| `scripts/merge_sentinel2.py` | Merge measurement CSVs from several team members |
| `scripts/download_metsaregister_eraldis_element.py` | Metsaregister composition records |
| `scripts/download_metsaregister_valid_eraldis.py` | 2022+ stand polygons with complete composition |
| `scripts/build_metsaregister_sentinel2_splits.py` | Unique and subregion-split GeoPackages |
| `scripts/merge_sentinel2_stats_to_split.py` | Attach downloaded statistics to the split |
| `scripts/csv_to_parquet.py` | Compress a large statistics CSV to Parquet for sharing |
| `scripts/validate_sentinel2_download.py` | Validate the 2022 Sentinel-2 download (coverage, intervals, values, merge) |
| `scripts/prepare_stand_aux_features_2022.py` | Elevation, canopy height (nDSM) and soil per 2022 stand |
| `scripts/validate_stand_aux_features_2022.py` | Validate those features against the team tables and the old canopy raster |
| `scripts/predict_2022_best_models.py` | Retrain and score EXP038/EXP076 on all 2022 stands (`--aux` adds height and soil) |
| `scripts/compare_aux_vs_s2_2022.py` | Paired comparison of the Sentinel-2-only and `--aux` runs |
| `scripts/export_labels_2022.py` | Shared labels and train/val/test split for every 2022 model |
| `scripts/prepare_metsaregister_2022_features_v2.py` | Feature table with period-averaged signatures and seasonal means |
| `scripts/train_transformer_2022.py` | Temporal Transformer on all 2022 stands (`--classes 6` drops MUU) |
| `scripts/evaluate_2022_models.py` | Score all 2022 models on the same stands and build the ensemble |
| `scripts/robustness_2022.py` | Seed spread, confidence intervals, like-for-like XGBoost and the ten-class model |

Large data files are not in git; see the data tables in the documents above.
