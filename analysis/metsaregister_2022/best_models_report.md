# Best models on the whole Metsaregister 2022 dataset

The best classifier (EXP038, hierarchical XGBoost, dominant species) and the best composition model (EXP076, multi-output XGBoost, seven species groups) were retrained on the 2022 Sentinel-2 dataset: 703,343 stands in all eight subregions. Results are split into **single-species stands**, where the dominant share is at least 80 %, and **mixed stands**, where it is below 80 %. The 80 % cut-off is the purity threshold of the original project sample. The 2022 set has no purity or area filter: 322,229 stands are single-species and 381,114 are mixed.

Script: `scripts/predict_2022_best_models.py`. Metric tables are in [`best_models/`](best_models/), with the prefix `s2_` for this Sentinel-2-only run. Each stand has one prediction in `outputs/metsaregister_2022/s2_predictions.csv`, which is not in git (150 MB). Validation stands come from the train-only model. Test and train stands come from the train+val model, and train predictions are in-sample. All scores below are on the 111,484 test stands unless noted. Validation scores agree with test to within about 1 point.

## Setup

- **Recipes:** EXP038 and EXP076 are unchanged: 14 band and index means per 10-day window, 18 species-signature meta-features, median imputation, the same hierarchy, oversampling and balanced weights, `n_estimators=400, max_depth=6, learning_rate=0.1, random_state=42`. Protocol: train → validation, then train+val → test.
- **Forced differences:** the 2022 stands have no height, soil or clearcut-overlap inputs, so these were omitted. XGBoost ran on CUDA. Of the 536 features, 505 are used; the height-based meta-features are empty.
- **Labels:** labels come from the layer 1 composition, or from layer "-" when layer 1 doesn't sum to 100. Species are pooled into HB, KS, KU, LM, LV, MA and MUU. The dominant species is the largest pooled share, and it agrees with the register's `peapuuliik_kood` for 97.8 % of stands.
- **Splits:** 488,044 train, 103,815 validation and 111,484 test stands. Test is the largest share of each subregion's 5 km grid split.

## Dominant species (EXP038)

| Test stands | n | Accuracy | Balanced acc. | Macro F1 | Kappa | Prediction is top-1 or top-2 species | Mean true share of predicted species |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 111,484 | 67.7 % | 65.0 % | 0.580 | 0.593 | 83.1 % | 57.9 % |
| Single-species | 50,521 | **80.5 %** | 74.2 % | **0.672** | 0.748 | 86.6 % | 74.8 % |
| Mixed | 60,963 | **57.1 %** | 57.8 % | **0.507** | 0.463 | 80.2 % | 43.9 % |
| Single-species, ≥ 1 ha | 19,225 | 87.1 % | — | 0.705 | — | — | — |

The ≥ 1 ha single-species row matches the old project's sample definition. On it, the retrained model reaches 87.1 % accuracy and 0.705 macro F1. The PCA benchmark had 83.4 % and 0.610 on Subregions 1–4 for the same model. A larger, eight-region training set more than offsets the missing height and soil inputs.

**Accuracy depends mostly on how pure the stand is:**

| Dominant share | <40 | 40–49 | 50–59 | 60–69 | 70–79 | 80–89 | 90–99 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Accuracy | 34 % | 43 % | 52 % | 61 % | 70 % | 77 % | 84 % | 80 % |

In mixed stands, a "wrong" prediction is usually the second species: 80 % of mixed-stand predictions name the top-1 or top-2 species. Accuracy falls on mixed stands because a single label can't describe them, not because the model fails on them.

**Per species, test, F1 for single-species / mixed stands:**
- **MA:** 0.925 / 0.695
- **KS:** 0.813 / 0.600
- **KU:** 0.793 / 0.583
- **LV:** 0.753 / 0.498
- **LM:** 0.609 / 0.464
- **HB:** 0.558 / 0.445
- **MUU:** 0.249 / 0.265

**Error patterns:**
- KS has the lowest recall among the main species (59.8 %). It is often predicted as KU, HB, LV or LM.
- The balanced weighting over-predicts MUU: 4,605 stands are predicted MUU against 1,237 true MUU, so MUU precision is only 0.16.
- Subregions are consistent, at 66–74 % accuracy.
- Accuracy rises with stand area: 62 % below 0.5 ha and 79 % at 5 ha or more.
- Accuracy rises with the number of cloud-free windows: 64 % with fewer than 18 windows and 73–78 % with 21 or more.
- Young stands score poorly. Development class S scores 43 %, N scores 54 % and A (bare land) scores 30 %. Middle-aged stands (K) score 78 %. The canopy of a young stand doesn't yet show its recorded composition.

## Species composition (EXP076)

Reassignment error is half the summed absolute share errors. It is the percentage of a stand's composition that would have to move to match the register. Lower is better. The baseline predicts the mean training composition for every stand.

| Test stands | Reassignment error | Area-weighted | Median | Baseline | Largest share correct |
|---|---:|---:|---:|---:|---:|
| All | 31.3 pp | 26.5 pp | 28.1 pp | 58.9 pp | 71.2 % |
| Single-species | 33.0 pp | 26.3 pp | 29.1 pp | 70.6 pp | 83.3 % |
| Mixed | 29.8 pp | 26.7 pp | 27.6 pp | 49.2 pp | 61.3 % |

- **Single vs mixed:** the model removes 53 % of the baseline error on single-species stands and 39 % on mixed ones. In absolute terms, mixed stands have the lower error. Monocultures (100 % one species) have the highest error, 36.5 pp, because the model splits its estimate across several species instead of giving one species everything.
- **Stand size:** error is 38.2 pp below 0.5 ha, 27.9 pp at 1–2 ha and 20.9 pp at 5 ha or more. This explains most of the gap to the PCA benchmark's 26.6 pp, which covered only stands of at least 1 ha and at least 80 % purity.
- **Development class:** young and bare stands are hardest. S scores 49.8 pp, N 38.7 pp and A 64.7 pp, against 25.6 pp for K.
- **Per species:** test R² is highest for MA (0.77) and between 0.45 and 0.56 for the other main species; MUU is 0.26. Mean absolute error where the species is present ranges from 8.8 pp (MUU) to 17.9 pp (LV).

**Composition model as a classifier.** Taking the largest predicted share as the dominant species gives higher accuracy than EXP038. Overall it scores 71.2 % against 67.7 %, single-species 83.3 % against 80.5 %, and mixed 61.3 % against 57.1 %. Its macro F1 is similar (0.587 against 0.580), but its balanced accuracy is much lower (55.1 % against 65.0 %). EXP038's class balancing trades overall accuracy for recall of the rare species: HB, LM and MUU.

## Comparison with the benchmarking commit (d0c75e4)

The earlier benchmark reported EXP038 at 83.4 % / 0.610 macro F1 and EXP076 (seven groups) at 26.7 pp. Its test set was the original project sample: about 6,000 stands in Subregions 1–4, all at least 1 ha and at least 80 % one species, with clearcut-overlap stands removed. Those stands are 17.7 % of the 2022 register. Narrowing the 2022 test set step by step to that population:

| 2022 test stands | n | EXP038 accuracy / macro F1 | EXP076 error | EXP076 largest share correct |
|---|---:|---:|---:|---:|
| All | 111,484 | 67.7 % / 0.580 | 31.3 pp | 71.2 % |
| Subregions 1–4 | 50,379 | 68.8 % / 0.588 | 30.3 pp | 72.6 % |
| + at least 1 ha | 22,330 | 71.9 % / 0.599 | 26.1 pp | 76.1 % |
| + dominant share at least 80 % | 9,376 | **87.0 % / 0.696** | **25.0 pp** | 90.3 % |
| Stands that were in the original test split, Subregions 1–4 | 947 | 89.2 % / 0.687 | 23.0 pp | 93.1 % |

The purity filter accounts for most of the difference (+15 points of accuracy); the area filter adds 3. On the benchmark's own population the 2022 models score higher than the benchmark did. The labels are not the cause: for all 81,416 stands in both datasets, the 2022 dominant species and the ≥ 80 % flag agree exactly with the original sample.

## With canopy height, elevation and soil

Both models were retrained with the auxiliary features from [aux_features.md](aux_features.md). Everything else stayed the same: recipe, splits and seed. The run used `predict_2022_best_models.py --aux`, and its tables are in [`best_models/`](best_models/) with the prefix `aux_`. Paired scores are in [`best_models/aux_vs_s2.csv`](best_models/aux_vs_s2.csv) (written by `scripts/compare_aux_vs_s2_2022.py`).

**Features added:** 128, mapped onto EXP038's own auxiliary inputs.
- **Canopy height:** mean, median, SD and max, which EXP038 called `height_*`. The minimum is left out because it is almost always 0 in the nDSM.
- **Extra canopy measures:** 90th percentile and the share of pixels at least 2 m high.
- **Elevation:** mean and SD.
- **Soil texture:** sand, silt, clay and organic carbon.
- **Soil type:** one-hot columns for the EstSoil-EH soil type.
- **Height meta-features:** the three EXP038 height-based features, which were empty before.

| Test stands | n | EXP038 accuracy, S2 → +aux | Macro F1 | EXP076 error | EXP076 largest share correct |
|---|---:|---:|---:|---:|---:|
| All | 111,484 | 67.7 → **68.9 %** | 0.580 → 0.593 | 31.3 → **30.1 pp** | 71.2 → 72.8 % |
| Single-species | 50,521 | 80.5 → 82.0 % | 0.672 → 0.688 | 33.0 → 31.6 pp | 83.3 → 84.9 % |
| Mixed | 60,963 | 57.1 → 58.2 % | 0.507 → 0.518 | 29.8 → 28.8 pp | 61.3 → 62.9 % |
| Benchmark population (S1–4, ≥ 1 ha, ≥ 80 %) | 9,376 | 87.0 → **88.4 %** | 0.696 → 0.724 | 25.0 → 23.9 pp | 90.3 → 91.4 % |

- **The gain is small but consistent.** It shows on validation as well as test, in every subregion, and for every species' F1.
- **EXP038 changes:** on test it corrects 7,010 stands and newly gets 5,634 wrong. The net gain of 1,376 is far beyond chance (McNemar z ≈ 12).
- **Largest gains** are where Sentinel-2 alone was weakest: young and regeneration stands improve by 3–5 points (S 43.3 → 47.9 %, N 53.7 → 56.9 %), along with HB (F1 +0.030) and Subregion 8.
- **No gain in middle-aged and pre-mature stands (K, V).**
- **Feature importance:** the new features carry 14 % of total importance in both models. The most used are the soil type (`GI` ranks 6th of 636), canopy median height (11th), elevation SD (14th) and clay content.
- **Smaller than the old project's gain.** There, height and soil raised EXP038 from 83.4 % to 86.8 % on Subregion 2. With 13 times more training stands, much of what height and soil add seems to be already learnt from the Sentinel-2 time series. The inputs also differ: a different canopy product, and EstSoil-EH instead of the original soil raster.

## Takeaways

1. On the population the project was designed for (single-species stands of at least 1 ha), the retrained EXP038 reaches 87 % accuracy using Sentinel-2 alone, and 88.4 % with canopy height, elevation and soil added. The auxiliary features help most for young stands and HB.
2. On all 2022 stands, accuracy drops to 68 %, mainly because 55 % of stands are mixed. For mixed stands, the composition output is the more meaningful product: 30 pp reassignment error, against a 49 pp baseline.
3. Small stands (below 0.5 ha) and young stands (S, N) are the main sources of error for both models. They are worth reporting as separate strata, or excluding when a use case doesn't need them.
4. If overall accuracy matters more than rare-species recall, the composition argmax is the better dominant-species predictor. If HB, LM and MUU recall matter, keep EXP038.

## Caveats

- **No clearcut filter:** stands logged between inventory and 2025 keep their old labels, which adds label noise, especially in class A.
- **Label timing:** inventory dates run from 2022 to 2026, while all imagery is from 2025.
- **No hyperparameter tuning:** both models keep the project's untuned defaults. Validation was used only for reporting.
- **In-sample train predictions:** the predictions on train stands are in-sample and are excluded from every score.
