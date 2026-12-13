# Metsaregister 2022: feature engineering, Transformer and ensemble

All results on this page use the same stands: the shared split in `data/intermediate/metsaregister_2022_labels.parquet`, with 488,044 training, 103,815 validation and 111,484 test stands. Model choices (epochs, model size, ensemble weights) were made on the validation split only. The test split was scored after those choices.

**Headline: the dominant species is right for 78.9 % of test stands (6 classes).** The best XGBoost scores 71.2 % on the same stands and labels.

## 1. Labels: six classes without MUU

The MUU class ("other species") was the weakest: F1 0.26 with XGBoost and 0 with the earlier neural networks. In the six-class setup:
- A stand whose largest share is MUU (8,378 stands, 1.2 %) is labelled with its largest main species instead. 7,652 stands are relabelled this way, most often to KS, LV or HB; that species' median share is 24 %.
- 726 stands with no main species at all (0.1 %) are left out.
- The composition models (EXP076 and the Transformer's composition head) still predict all seven groups, MUU share included.

Column `dominant6` in the labels table holds the six-class label, and `dominant` the original seven-class one.

**Effect of dropping MUU (test, same 111,484 stands, same settings):**

| Model | 7 classes | 6 classes | Same-label stands (no MUU), 7 → 6 |
|---|---:|---:|---:|
| Transformer (width 64) | 77.9 % | 78.3 % | 78.2 → 78.6 % |
| XGBoost + v2 features | 69.2 % | 71.2 % | 69.2 → 71.4 % |

- **Transformer: dropping MUU helps by only about half a point.** The seven-class Transformer predicts MUU 1,146 times and is right 49 % of the time, so a seven-class version is a reasonable alternative.
- **XGBoost: 2 points.** Its hierarchy predicts MUU 4,666 times, and 83 % of those are wrong.

**All species instead of seven groups.** The register has 22 species that dominate at least one stand. The six main species dominate 98.8 % of stands. The next four are willow (RE, 2,160 stands), oak (TA, 1,678), ash (SA, 1,058) and maple (VA, 906). Each of the other 12 dominates fewer than 350 stands. MUU is the sum of the minor species, so it can be the largest group even when the single largest species is a main one (about 1,000 stands).

## 2. Feature engineering (`scripts/prepare_metsaregister_2022_features_v2.py`)

This is a robust version of the team's `prepare_metsaregister_2022_features.py`. That script is unchanged, because the temporal-network scripts check its hash.
- **Species-signature features average a period of windows** instead of reading one 10-day window. Single windows are often cloudy: 2025-05-21 is missing for 69 % of stands and 2025-07-20 for 55 %. With period averages, the July index is missing for 9.4 % of stands, and the spring NDVI change for 0.5 %.
- **Seasonal means for all 14 measurements**, not only NDVI, NDMI and NBR.
- **April–October max, median and range** of NDVI, NDRE and NDMI.
- The number of usable windows.

The output, `data/processed/metsaregister_2022_features_v2.parquet` (1.1 GB, not in git), has 703,502 stands and 730 columns.

**Effect on XGBoost (7 classes, test):** 68.9 % → 69.2 % accuracy and 30.1 → 30.0 pp composition error (`cls7_model_comparison.csv`). The gain is small, because XGBoost already sees every 10-day window.

## 3. Results (6 classes, test, 111,376 stands)

| Model | Accuracy | Macro F1 | Composition error (pp) | Area-weighted accuracy |
|---|---:|---:|---:|---:|
| XGBoost EXP038/EXP076 + v2 features | 71.2 % | 0.666 | 29.9 | 75.1 % |
| Transformer (width 64, 2 layers) | 78.3 % | 0.746 | 22.9 | 81.7 % |
| Transformer large (width 128, 3 layers) | 78.5 % | 0.747 | 22.3 | 81.9 % |
| Average of the two Transformers | 78.9 % | 0.753 | 22.3 | 82.2 % |
| **Ensemble: 0.05 XGBoost + 0.95 Transformer pair** | **78.9 %** | **0.753** | **22.3** | **82.2 %** |

- **XGBoost adds almost nothing to the ensemble.** The weight search on validation gave XGBoost 0.05 for species and 0 for composition. Averaging two Transformers helped more: +0.6 points on validation.
- **Composition error falls from 29.9 to 22.3 pp.**

**By stand group (test accuracy, XGBoost → ensemble):**

| Group | Stands | XGBoost | Ensemble |
|---|---:|---:|---:|
| Single-species (≥ 80 %) | 50,413 | 84.1 % | 90.8 % |
| Mixed | 60,963 | 60.4 % | 69.1 % |
| Old benchmark population (S1–4, ≥ 1 ha, ≥ 80 %) | 9,370 | 89.5 % | 94.7 % |
| Area < 0.5 ha | 34,814 | 66.5 % | 74.8 % |
| Area ≥ 2 ha | 20,334 | 77.3 % | 84.2 % |
| Development class A (bare land) | 207 | 36.2 % | 42.5 % |
| Development class S (young stand) | 7,316 | 49.6 % | 57.1 % |
| Development class N (pole stand) | 17,527 | 59.1 % | 68.9 % |
| Development class K (mature) | 34,384 | 79.8 % | 86.5 % |

Across subregions, accuracy ranges from 77.8 % (Subregion 2) to 84.1 % (Subregion 1).

**Per species (ensemble, test):**

| Species | Precision | Recall | F1 | Stands |
|---|---:|---:|---:|---:|
| MA | 0.87 | 0.89 | 0.88 | 27,301 |
| KS | 0.84 | 0.74 | 0.79 | 38,203 |
| LV | 0.72 | 0.79 | 0.76 | 11,183 |
| KU | 0.73 | 0.76 | 0.75 | 21,829 |
| HB | 0.63 | 0.70 | 0.66 | 9,053 |
| LM | 0.57 | 0.72 | 0.64 | 3,807 |

**Most errors are near misses.** In 83 % of wrong answers, the predicted species does grow in the stand. The largest confusions are KS → KU (2,926), KS → HB (2,014), KU → KS (1,934) and KS → MA (1,863).

**Confidence (`cls6_ensemble_coverage.csv`).** Stands sorted by the ensemble's top probability:

| Most confident share of stands | Accuracy | Lowest probability kept |
|---:|---:|---:|
| 25 % | 99.4 % | 0.98 |
| 50 % | 96.2 % | 0.88 |
| 70 % | 90.6 % | 0.71 |
| 90 % | 83.1 % | 0.50 |
| 100 % | 78.9 % | 0.23 |

## Caveats

- **Inputs differ.** The Transformer sees 32 measurements per window: means and medians, plus EVI and CIRE. XGBoost uses the 14 means of the original EXP038 recipe. Part of the gap may come from the inputs rather than the architecture.
- **Training data differ.** XGBoost's test model is trained on train + validation (the EXP038 protocol). The Transformers are trained on train only, with the epoch chosen on validation.
- **Not directly comparable with older results.** Six-class scores can't be compared one-to-one with the seven-class scores in [best_models_report.md](best_models_report.md). Most of the jump comes from the model, not the labels: on seven classes the Transformer alone scores 77.9 % against XGBoost's 69.2 %.
- **Labels and images are from different years.** Labels come from inventories in 2022 or later; the imagery is from 2025. Stands felled in between are still in the data.

## Reproduce

```bash
python scripts/export_labels_2022.py                                   # labels + split (committed)
python scripts/prepare_metsaregister_2022_features_v2.py               # feature table, ~5 min
python scripts/predict_2022_best_models.py --features-table data/processed/metsaregister_2022_features_v2.parquet               # fe, ~22 min
python scripts/predict_2022_best_models.py --features-table data/processed/metsaregister_2022_features_v2.parquet --label-set 6 # fe6, ~16 min
python scripts/train_transformer_2022.py --classes 6 --patience 30                                                              # ~5 min on an RTX 2070S
python scripts/train_transformer_2022.py --classes 6 --patience 40 --epochs 40 --width 128 --layers 3 --lr 1e-3 \
    --out-predictions outputs/metsaregister_2022/tf6_large_predictions.parquet \
    --out-run analysis/metsaregister_2022/best_models/tf6_large_run.json --checkpoint outputs/metsaregister_2022/tf6_large_model.pt  # ~10 min
python scripts/evaluate_2022_models.py --classes 7
python scripts/evaluate_2022_models.py --classes 6
```

The Transformer needs PyTorch with CUDA (`pip install torch --index-url https://download.pytorch.org/whl/cu128`).
