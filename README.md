# Tree species in Estonian forests from satellite data

We predict the main tree species of a forest stand from a season of Sentinel-2 satellite images. The labels come from the Estonian forest register (Metsaregister): about 700,000 stands inventoried in 2022 or later.

![Predicted main tree species of every stand](analysis/metsaregister_2022/figures/species_map_2022.png)

| Model (6 species, same 111,376 test stands) | Accuracy | Macro F1 |
| --- | ---: | ---: |
| XGBoost, same satellite measurements | 72.6 % | 0.681 |
| One Transformer (width 128, mean of 3 seeds) | 78.7 % | 0.748 |
| **Average of six Transformers (final)** | **79.4 %** | **0.758** |

Models were chosen on a separate validation set. Method, confidence intervals and limitations: [models_2022_report.md](analysis/metsaregister_2022/models_2022_report.md).

Team project for the machine learning course at the University of Tartu.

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

## Reproducing the 2022 results

The final model (average of six Transformers, 79.4 % test accuracy on six classes) can be
rebuilt on any machine with an NVIDIA GPU, without the TreeSpecies checkout.

1. **Code and small data:** `git pull`. This brings the scripts, the shared labels and split
   (`data/intermediate/metsaregister_2022_labels.parquet`) and the canopy-height and soil
   features.
2. **Sentinel-2 data (not in git, 2.5 GB):** get
   `metsaregister_2022_sentinel2_split.parquet` from the team and put it in
   `data/intermediate/`.
3. **Environment (Python 3.14, see [setup.MD](setup.MD)):**
   ```bash
   pip install -r requirements-2022.txt
   pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
   ```
4. **Run:**
   ```bash
   python scripts/reproduce_2022.py                  # final model: ~45 min on an RTX 2070S
   python scripts/reproduce_2022.py --with-xgboost   # + XGBoost comparison: ~1 h more
   python scripts/reproduce_2022.py --all            # + 7- and 10-class models
   python scripts/reproduce_2022.py --experiments    # + ablation, learning curve, architecture search: ~1.5 h
   python scripts/experiments_2022.py --seeds 42 1 2 --size both   # those experiments in full: ~10 h
   ```
   It skips steps whose output already exists, and ends by printing the test scores next to the
   committed ones. GPU training isn't bit-for-bit deterministic, so expect differences of about
   0.1 points. The run rewrites the tables in `analysis/metsaregister_2022/best_models/`; `git diff`
   shows what changed.

Without an NVIDIA GPU, add `--device cpu` for XGBoost; the Transformers then train on the CPU,
which takes hours. Results and method: [models_2022_report.md](analysis/metsaregister_2022/models_2022_report.md).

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
| `scripts/error_map_2022.py` | Map of the final model's accuracy on a 10 km grid (`analysis/metsaregister_2022/figures/`) |
| `scripts/species_map_2022.py` | Maps of predicted species and of wrong predictions for every stand (spatial cross-validation) |
| `scripts/experiments_2022.py` | Transformer input ablation, learning curve, architecture (GRU, TempCNN) and hyperparameter search; quick or full |
| `scripts/reproduce_2022.py` | Runs all of the above in order (see "Reproducing the 2022 results") |

Large data files are not in git; see the data tables in the documents above.
