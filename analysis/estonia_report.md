# Estonia forest evaluation coverage

The PCA column uses the same test stands as the earlier scores in each table. The PCA models were refitted on a larger training set without height or soil, so the score differences reflect both PCA and the change in training data. [Sentinel-2 PCA benchmark](pca_benchmark/sentinel2_pca_benchmark.md)

The supplied Sentinel-2 export supports a pooled test across Subregions 1–4. It contains training observations only for Subregion 5 and no observations for Subregions 6–8. The table compares the export with the project's original test split.

| Subregion | Project test stands | Export test stands | Dominant species scored | Species percentages scored |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1,096 | 1,096 | 1,092 | 972 |
| 2 | 1,615 | 1,584 | 1,479 | 1,022 |
| 3 | 1,782 | 1,661 | 1,661 | 1,464 |
| 4 | 2,452 | 1,820 | 1,820 | 1,625 |
| 5 | 1,666 | 0 | 0 | 0 |
| 6 | 2,273 | 0 | 0 | 0 |
| 7 | 2,342 | 0 | 0 | 0 |
| 8 | 2,795 | 0 | 0 | 0 |
| **Total** | **16,021** | **6,161** | **6,052** | **5,083** |

The export contains 38.5% of the project's test stands. The project's sample itself requires stands of at least 1 ha and an original dominant-species share of at least 80%. The pooled scores describe this available test sample. An estimate for Estonia's whole forest area needs geographically representative labeled test data, including missing regions, smaller stands and mixed stands.

## How the saved models were scored

- Excluded 105 export test stands flagged for over 20% clearcut overlap. Then excluded four original train or validation IDs for the dominant-species evaluation and 257 for composition. The composition cohort also excluded 716 stands without valid first-layer shares.
- In the **available auxiliary** run, each task prioritized its original stand feature table, then used the other table where necessary. The local height raster filled gaps for polygons fully covered by it. Height and soil were available for almost all scored Subregion 2 stands. Outside Subregion 2, the dominant-species evaluation had measured height for 20 stands and measured soil for three. The composition evaluation had measured height for 24 stands and measured soil for seven.
- In the **Sentinel-2 inputs only** run, every stand had its measured height and soil withheld. The original imputers handled missing heights and the existing encoding handled missing soil. Both runs used the same saved models and test stands. The STEP1 baseline was originally trained using Sentinel-2 inputs alone.

## Dominant species

| Model | Accuracy with available inputs | Macro F1 with available inputs | Sentinel-2 only (accuracy / macro F1) | Sentinel-2 + PCA (accuracy / macro F1) |
| --- | ---: | ---: | ---: | ---: |
| EXP038 hierarchical XGBoost | **81.1%** | **0.614** | **80.3% / 0.585** | **83.4% / 0.610** |
| EXP032 hierarchical random forest | 79.1% | 0.543 | 78.8% / 0.518 | 79.6% / 0.552 |
| STEP1 Sentinel-2 random forest | 78.6% | 0.537 | 78.6% / 0.537 | 79.9% / 0.554 |

EXP038 stayed ahead in the pooled evaluation under both input modes. With available inputs, regional macro F1 was 0.476 in Subregion 1, 0.668 in Subregion 2, 0.459 in Subregion 3 and 0.508 in Subregion 4. Withholding Subregion 2 height and soil lowered its F1 to 0.591. Regional scores reflect both the available inputs and local class frequencies.

## Species percentages

All four variants scored the same 5,083 stands, covering 12,194 ha in the registry. Every scored stand was at least 1 ha. Reassignment error is how much of a stand's predicted composition would need to move between species to match the Forest Register. Lower is better.

| Model | With available height and soil | Sentinel-2 only | Sentinel-2 + PCA |
| --- | ---: | ---: | ---: |
| EXP050 RF, 28 species | 42.25 pp | **42.46 pp** | 29.44 pp |
| EXP076 XGBoost, 28 species | 42.20 pp | 42.80 pp | 26.81 pp |
| EXP076 XGBoost, seven groups | **41.87 pp** | 42.48 pp | **26.71 pp** |
| EXP076 XGBoost, seven groups, trained on stands ≥1 ha | 42.81 pp | 43.48 pp | **26.71 pp** |

The seven-group PCA scores are identical because both variants trained on the same stands. The [original composition metrics](estonia_composition_summary.csv) also give area-weighted error and accuracy for the largest share.

- The 28-species random forest and XGBoost were effectively tied on the broader sample with available inputs. The random forest had 0.34 pp lower error with only Sentinel-2 and 0.31 pp lower area-weighted error with available inputs. XGBoost identified the largest recorded species about four percentage points more often with available inputs.
- Pooling the 28-species XGBoost outputs into seven groups gave 42.07 pp reassignment error, close to 41.87 pp for the dedicated seven-group model. The fixed mean-training composition baselines were 68.57–69.49 pp across the four variants.
- The 28-species XGBoost's average largest predicted share was 55.9%, versus 93.2% recorded. When LV was present, its share MAE was 34.6 pp across 1,004 stands. Twelve of the 28 output species had zero positive examples, so their ability to recover nonzero shares remains unmeasured.

## Reproduction and missing inputs

Run `python outputs/analysis/sentinel2_drive_evaluation/evaluate_estonia.py` from the project root. The accompanying CSVs contain pooled and regional scores, individual species metrics, and stand predictions. The missing-stand CSV lists the 9,860 original project test stands absent from the export's test set. Covering these would complete the existing project's test split. A nationwide estimate additionally needs a representative labeled forest sample and comparable height and soil coverage if the full models are to be evaluated.
