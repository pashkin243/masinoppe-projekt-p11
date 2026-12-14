# Metsaregister 2022: feature engineering, Transformer and ensemble

All results on this page use the same stands: the shared split in `data/intermediate/metsaregister_2022_labels.parquet`, with 488,044 training, 103,815 validation and 111,484 test stands. Model choices (epochs, model size, ensemble weights) were made on the validation split only. The test split was scored after those choices.

**Headline: the dominant species is right for 79.4 % of test stands (6 classes; 95 % CI 79.1–79.6 %).** XGBoost with the same inputs scores 72.6 % on the same stands and labels. The final model is the average of six Transformers; seeds change a single model by only ±0.15 points.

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

| Model | Accuracy (95 % CI) | Macro F1 | Composition error (pp) | Area-weighted accuracy |
|---|---:|---:|---:|---:|
| XGBoost EXP038/EXP076 + v2 features (14 means per window) | 71.2 % (70.9–71.4) | 0.666 | 29.9 | 75.1 % |
| XGBoost, same 32 measurements per window as the Transformer | 72.6 % (72.4–72.9) | 0.681 | 29.0 | 76.5 % |
| One Transformer, width 64 (mean of 3 seeds) | 78.4 % ± 0.14 | 0.746 | 22.9 | — |
| One Transformer, width 128 (mean of 3 seeds) | 78.7 % ± 0.17 | 0.748 | 22.4 | — |
| **Average of all 6 Transformers (final model)** | **79.4 % (79.1–79.6)** | **0.758** | **22.1** | **82.6 %** |

- **Final model: the average of six Transformers** (two sizes × seeds 42, 1, 2). It was chosen on validation, where it scored 79.6 %, against 79.3 % for the best pair and 78.9 % for one large model.
- **XGBoost adds nothing.** The weight search on validation gave XGBoost weight 0, for both species and composition.
- **The Transformer's lead is the model, not its inputs.** Given the same 32 measurements, XGBoost rises only from 71.2 to 72.6 %. The remaining 6.8-point gap is significant: the Transformer is right on 12,173 test stands where XGBoost is wrong, and XGBoost on 4,661 where the Transformer is wrong (McNemar z = 58).
- **Composition error falls from 29.0 to 22.1 pp.**

Tables: `cls6_model_comparison.csv`, `robustness_seed_summary.csv`, `robustness_final_vs_xgboost.csv`.

**By stand group (test accuracy, XGBoost with 32 measurements → final model):**

| Group | Stands | XGBoost | Final |
|---|---:|---:|---:|
| Single-species (≥ 80 %) | 50,413 | 85.3 % | 91.0 % |
| Mixed | 60,963 | 62.2 % | 69.8 % |
| Old benchmark population (S1–4, ≥ 1 ha, ≥ 80 %) | 9,370 | 90.5 % | 94.7 % |
| Area < 0.5 ha | 34,814 | 67.9 % | 75.5 % |
| Area ≥ 2 ha | 20,334 | 78.8 % | 84.6 % |
| Development class A (bare land) | 207 | 33.8 % | 40.1 % |
| Development class S | 7,316 | 50.3 % | 58.0 % |
| Development class N (young stand) | 17,527 | 60.1 % | 69.4 % |
| Development class L (pole stand) | 11,145 | 73.8 % | 82.6 % |
| Development class K (middle-aged) | 34,384 | 81.5 % | 86.8 % |
| Development class V (maturing) | 13,707 | 77.3 % | 83.4 % |
| Development class Y (mature) | 27,090 | 73.0 % | 79.2 % |

Across subregions, accuracy ranges from 78.3 % (Subregion 2) to 84.3 % (Subregion 1).

**Map (`figures/accuracy_map_2022.png`, `scripts/error_map_2022.py`).** Accuracy on a 10 km grid, using the 215,062 validation and test stands (the final model's Transformers never trained on either), squares with at least 50 stands. The islands (Subregion 1: Saaremaa, Hiiumaa, Muhu) are clearly better, 84 % against 78–80 % in every mainland subregion; they also have more single-species stands (52 % against 40–50 %). On the mainland, better and worse squares are mixed, with no region where the model fails systematically. Squares hold about 500 stands each, so chance alone moves them by about ±2 points; the observed spread is ±4.

![Accuracy by 10 km square](figures/accuracy_map_2022.png)

**Whole-country maps from spatial cross-validation.** To cover every stand honestly, the labelled stands were split into 5 folds by 5 km block (seed 42) and one Transformer (width 64) was trained per fold on the other four (`train_transformer_2022.py --cv-fold 0..4`, ~4 min each). Every stand is then predicted by a model that never saw it. Out-of-fold accuracy is 78.3 % over 702,617 stands, matching a single Transformer on the test split (78.3 %).
- `figures/accuracy_map_2022_cv.png` (`error_map_2022.py --source cv`): the same accuracy map for all 509 squares with at least 50 stands. Islands 81 %, mainland subregions 77–79 %; same pattern as above.
- `figures/species_map_2022.png` (`species_map_2022.py`): every stand coloured by its predicted species.
- `figures/species_errors_map_2022.png`: the 152,736 wrong predictions (21.7 %), predicted species on the left and register species on the right. 40 % of the errors are stands that are birch in the register; the commonest are birch → spruce (18,244), spruce → birch (12,789) and birch → aspen (12,746). Counts by species pair: `figures/species_errors_table.csv`. Accuracy rises with the number of usable 10-day windows: 72.5 % with 12 or fewer, 84.0 % with 22 or more.

**Per species (final model, test):**

| Species | Precision | Recall | F1 | Stands |
|---|---:|---:|---:|---:|
| MA (pine) | 0.87 | 0.90 | 0.89 | 27,301 |
| KS (birch) | 0.84 | 0.76 | 0.80 | 38,203 |
| LV (grey alder) | 0.74 | 0.80 | 0.77 | 11,183 |
| KU (spruce) | 0.75 | 0.76 | 0.76 | 21,829 |
| HB (aspen) | 0.65 | 0.71 | 0.68 | 9,053 |
| LM (black alder) | 0.60 | 0.73 | 0.66 | 3,807 |

**Most errors are near misses.** In 84 % of wrong answers, the predicted species does grow in the stand. The largest confusions are KS → KU (2,827), KU → KS (2,010), KS → MA (1,842) and KS → HB (1,839).

**Confidence (`cls6_ensemble_coverage.csv`).** Stands sorted by the final model's top probability; the ranking uses no true labels:

| Most confident share of stands | Accuracy | Lowest probability kept |
|---:|---:|---:|
| 25 % | 99.5 % | 0.99 |
| 50 % | 96.5 % | 0.89 |
| 70 % | 91.0 % | 0.71 |
| 90 % | 83.6 % | 0.50 |
| 100 % | 79.4 % | 0.21 |

## 4. Ten classes: minor species as their own classes

This setup adds willow (RE), ash (SA), oak (TA) and maple (VA) as classes. The label is the largest single species among the ten; 140 stands with none of them are left out (column `dominant10`). It was trained as one Transformer (width 64, seed 42), so it compares with that model's 78.3 %.

- **Overall test accuracy: 77.4 %, macro F1 0.57.**
- **The main species lose about a point.** On stands whose label is a main species in both setups, accuracy is 77.6 % (ten classes) against 78.5 % (six classes).
- **49 % of minor-species stands are recognised** (875 test stands).

| Species | Precision | Recall | F1 | Test stands |
|---|---:|---:|---:|---:|
| TA (oak) | 0.36 | 0.69 | 0.47 | 257 |
| VA (maple) | 0.27 | 0.45 | 0.34 | 155 |
| RE (willow) | 0.24 | 0.48 | 0.32 | 311 |
| SA (ash) | 0.12 | 0.25 | 0.16 | 152 |

Oak is found fairly often, but most oak predictions are wrong. The ten-class model is worth using only if these species matter to the end user, and then with a confidence threshold. Table: `robustness_tf10_per_species.csv`, `robustness_tf10_vs_tf6.csv`.

## 5. How much do the extra data help? (quick version)

`scripts/experiments_2022.py`, one Transformer (width 64, seed 42), six classes, test split. Seeds move one model by about ±0.15 points, so smaller differences are noise. The full version (three seeds, both sizes, ~5 h) is `python scripts/experiments_2022.py --seeds 42 1 2 --size both`; it reuses these runs and trains only what is missing.

**Inputs added to the Sentinel-2 sequence (`experiments_ablation.csv`):**

| Inputs | Validation | Test | Composition error (pp) |
|---|---:|---:|---:|
| Sentinel-2 sequence only | 78.0 % | 77.7 % | 23.9 |
| + seasonal and signature features | 78.0 % | 77.7 % | 23.7 |
| + soil (on top of the seasonal features) | 77.9 % | 77.6 % | 23.6 |
| + canopy height and elevation (on top of the seasonal features) | 78.6 % | 78.3 % | 22.9 |
| All inputs | 78.7 % | 78.3 % | 23.0 |

- **The Sentinel-2 sequence alone gives 77.7 %.** The Transformer learns most of what the seasonal and signature features encode, so they add nothing.
- **Canopy height adds about 0.6 points and 0.7 pp composition error.** It helps most for black alder (+4.3 points), aspen (+3.7), young stands (N, +1.3) and pole stands (L, +1.1).
- **Soil adds nothing measurable** (within the seed spread).
- For comparison, canopy height and soil gave XGBoost +1.2 points: it gets less out of the raw time series.

**Learning curve (`experiments_learning_curve.csv`):**

| Training stands | Validation | Test | Composition error (pp) |
|---|---:|---:|---:|
| 10 % (~49,000) | 75.2 % | 74.9 % | 26.2 |
| 25 % (~122,000) | 77.0 % | 76.8 % | 24.7 |
| 50 % (~244,000) | 78.0 % | 77.7 % | 23.8 |
| 100 % (488,044) | 78.7 % | 78.3 % | 23.0 |

Each doubling of the training data adds less: +1.9, +0.9, then +0.7 points. Another doubling would add roughly half a point, so more labels of the same kind aren't the main lever; different information (a second year of imagery, cleaner labels) is.

## 6. Architecture search (quick version)

`python scripts/experiments_2022.py --groups architecture tuning`: one run per setting (seed 42, six classes), all on the same inputs and split. Seeds move a single run by about ±0.15 points.

**Architectures (`experiments_architecture.csv`):**

| Model | Validation | Test | Composition error (pp) | Training time |
|---|---:|---:|---:|---:|
| TempCNN (3 convolution layers, width 64) | 77.7 % | 77.4 % | 24.9 | 2.6 min |
| Bidirectional GRU (2 layers, width 64) | 78.2 % | 78.0 % | 23.4 | 3.0 min |
| Transformer (2 layers, width 64; final setting) | 78.7 % | 78.3 % | 23.0 | 4.4 min |
| Average of the three | 79.1 % | 78.8 % | 23.3 | |

**Transformer hyperparameters, one change at a time (`experiments_tuning.csv`):**

| Setting | Validation | Test | Composition error (pp) |
|---|---:|---:|---:|
| Final: width 64, 2 layers, dropout 0.1, learning rate 2e-3 | 78.7 % | 78.3 % | 23.0 |
| Width 32, 1 layer | 77.5 % | 77.2 % | 24.4 |
| 4 layers | 78.9 % | 78.6 % | 22.6 |
| Width 128 | 78.9 % | 78.5 % | 22.6 |
| Dropout 0.25 | 78.4 % | 78.1 % | 23.5 |
| Learning rate 1e-3 | 78.5 % | 78.1 % | 23.3 |
| No composition loss | 78.3 % | 78.1 % | 70.8 (head untrained) |

- **The Transformer is the best single architecture**, ahead of the GRU (−0.3) and TempCNN (−0.9).
- **More capacity helps only a little.** Four layers or width 128 add about 0.2 points, at the edge of the seed noise; the width-128, 3-layer model with three seeds gave the same (78.7 % mean, section 3). A smaller model loses 1.1 points.
- **The composition loss also helps the species prediction** (+0.3 points without changing anything else).
- **The ensemble is saturated.** Adding the GRU and TempCNN to the final six-Transformer average changes validation accuracy from 79.62 to 79.60 %; adding them plus the deeper and wider Transformers gives 79.65 %. The final model stays the average of six Transformers.

The full search (three seeds and both sizes for every setting) is `python scripts/experiments_2022.py --seeds 42 1 2 --size both`, about 10 hours on one GPU. It reuses the quick runs and trains only what is missing, so it can also be run one seed at a time (`--seeds 1`, then `--seeds 2`).

## Caveats

- **Training data differ.** XGBoost's test model is trained on train + validation (the EXP038 protocol), and the Transformers on train only, with the epoch chosen on validation. This favours XGBoost.
- **Not directly comparable with older results.** Six-class scores can't be compared one-to-one with the seven-class scores in [best_models_report.md](best_models_report.md). On seven classes the Transformer scores 77.9 % and XGBoost 69.2 %.
- **Labels and images are from different years.** Labels come from inventories in 2022 or later; the imagery is from 2025. Stands felled in between are still in the data.

## Reproduce

`python scripts/reproduce_2022.py` runs these steps in order (see the root README). The individual commands:

```bash
python scripts/export_labels_2022.py                                   # labels + split (committed)
python scripts/prepare_metsaregister_2022_features_v2.py               # feature table, ~5 min
FT=data/processed/metsaregister_2022_features_v2.parquet
python scripts/predict_2022_best_models.py --features-table $FT                                  # fe, ~22 min
python scripts/predict_2022_best_models.py --features-table $FT --label-set 6                    # fe6, ~16 min
python scripts/predict_2022_best_models.py --features-table $FT --label-set 6 --all-measurements # fe6_all32, ~35 min
python scripts/train_transformer_2022.py --classes 7 --patience 30                               # tf, ~5 min on an RTX 2070S
python scripts/train_transformer_2022.py --classes 10 --patience 30                              # tf10
O=outputs/metsaregister_2022; B=analysis/metsaregister_2022/best_models
for s in 42 1 2; do
  sfx=$([ $s = 42 ] && echo "" || echo "_seed$s")
  python scripts/train_transformer_2022.py --classes 6 --patience 30 --seed $s \
    --out-predictions $O/tf6${sfx}_predictions.parquet --out-run $B/tf6${sfx}_run.json --checkpoint $O/tf6${sfx}_model.pt
  python scripts/train_transformer_2022.py --classes 6 --patience 40 --epochs 40 --width 128 --layers 3 --lr 1e-3 --seed $s \
    --out-predictions $O/tf6_large${sfx}_predictions.parquet --out-run $B/tf6_large${sfx}_run.json --checkpoint $O/tf6_large${sfx}_model.pt
done
python scripts/evaluate_2022_models.py --classes 7
python scripts/evaluate_2022_models.py --classes 6
python scripts/robustness_2022.py
python scripts/experiments_2022.py                    # quick ablation, learning curve, architectures, tuning
```

The Transformer needs PyTorch with CUDA (`pip install torch --index-url https://download.pytorch.org/whl/cu128`).
