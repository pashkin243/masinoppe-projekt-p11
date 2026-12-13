# Temporal model benchmarks

These are results from the team's local runs on the original 2025 stand dataset. Model selection used validation macro F1. The test split has been evaluated repeatedly, so its scores are useful comparisons, not a fresh final holdout.

## Data

- `data/intermediate/sentinel2_10day_stand_species.npz`: 44,083 stands, 36 ten-day windows, 32 Sentinel-2 measurements per window, seven dominant-species classes.
- Original split: 32,281 train / 5,641 validation / 6,161 test.
- Matched cohort for models with engineered features: 41,974 stands present in both auxiliary tables; 30,663 train / 5,423 validation / 5,888 test. All rows in the comparison below use this same cohort and seed 42.
- Engineered features use `data/intermediate/metsaregister_2022_stand_height_features.parquet` and `metsaregister_2022_stand_soil_features.parquet`, seasonal Sentinel-2 summaries, and species-signature formulas. Scaling and category selection fit on training stands only.

## Results

Historical, full-cohort test: PCA MLP scored **0.829 accuracy / 0.624 macro F1**; Sentinel-2 temporal CNN scored **0.854 / 0.626**. This cohort differs from the matched comparison below.

| Matched-cohort model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Sentinel-2 only | 0.874 | 0.669 | 0.861 | 0.641 |
| Sentinel-2 + engineered CNN | 0.895 | 0.697 | 0.879 | 0.679 |
| Sentinel-2 + engineered GRU | 0.905 | 0.715 | 0.895 | 0.702 |
| Sentinel-2 + engineered Transformer | **0.916** | **0.741** | **0.909** | **0.733** |

The Transformer is strongest on both splits. It uses one attention layer, width 32 and four heads; its best validation checkpoint was epoch 38. The bidirectional GRU uses hidden width 32 and selected epoch 21. The engineered CNN selected epoch 25. MUU F1 was zero for all three on the matched test set (12 examples).

Three fixed, equal-probability ensembles were checked on validation only. Transformer + CNN scored **0.916 / 0.730**, Transformer + GRU **0.918 / 0.737**, and all three **0.916 / 0.733**. None beat the Transformer's **0.741 macro F1**. No ensemble was scored on test.

## Reproduce the matched comparison

Run from the repository root with the project Python environment. Each command writes to a new directory under ignored `outputs/`; existing model bundles are not in Git.

```bash
python -u scripts/compare_temporal_cnn_engineered.py --export-dir outputs/combined_cnn_seed42
python -u scripts/evaluate_temporal_cnn_engineered_test.py --model-dir outputs/combined_cnn_seed42 --output-dir outputs/paired_test_seed42
python -u scripts/train_temporal_attention_engineered.py --output-dir outputs/temporal_attention_seed42
python -u scripts/evaluate_temporal_attention_test.py --output-dir outputs/temporal_attention_test_seed42
python -u scripts/train_temporal_gru_engineered.py --output-dir outputs/temporal_gru_seed42
python -u scripts/evaluate_temporal_gru_test.py --output-dir outputs/temporal_gru_test_seed42
python -u scripts/compare_temporal_ensembles.py --output-dir outputs/ensemble_validation_seed42
```

The scripts save exact metrics and checkpoints under `outputs/`. They also verify source hashes, so changing model or feature code requires new checkpoints. `scripts/predict_temporal_cnn_engineered.py` provides label-free predictions from the CNN bundle.

## Next dataset

The separate 2.48 GB `metsaregister_2022_sentinel2_split.parquet` has 15,278,820 measurement rows and is not in Git. It includes IDs and splits but no species labels. Download the composition records with `scripts/download_metsaregister_eraldis_element.py`, check the label join, then prepare a batched loader for roughly 703,000 stands. No neural model has been trained on this larger dataset yet. Compare future models with the existing [2022 XGBoost results](metsaregister_2022/README.md) on the same splits; scores from the original 2025 cohort are not directly comparable.
