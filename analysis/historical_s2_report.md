# Historical Sentinel-2 benchmark

The benchmark used the original Subregion 2 Sentinel-2 downloads and the saved models, with measured height and soil withheld from every stand. Missing auxiliary inputs went through the models' existing preprocessing. STEP1 is the baseline trained on Sentinel-2 inputs alone. The older and refreshed downloads both cover the 2025 season. The original composition inputs were daily observations averaged into the model's ten-day windows. The refreshed export supplies ten-day statistics directly.

## Dominant species

| Saved model | Original test, accuracy / macro F1 (1,510 stands) | Original paired, accuracy / macro F1 (1,479 stands) | Refreshed paired, accuracy / macro F1 (same 1,479 stands) |
| --- | ---: | ---: | ---: |
| EXP038 hierarchical XGBoost | **83.4% / 0.611** | **83.5% / 0.614** | **82.3% / 0.591** |
| EXP032 hierarchical RF | 80.6% / 0.577 | 80.9% / 0.583 | 79.8% / 0.552 |
| STEP1 spectral RF | 79.9% / 0.598 | 80.1% / 0.600 | 79.7% / 0.592 |

On the paired stands, all three classifiers scored higher with the original Sentinel-2 inputs. For EXP038, the change was 1.2 percentage points of accuracy and 0.022 macro F1. On the full original test set, using height and soil increased EXP038 from 83.4% to 86.8% accuracy and from 0.611 to 0.684 macro F1.

## Species percentages

Reassignment error is half the sum of absolute percentage-point errors across a stand's species shares. The first two columns show how the models perform across their historical cohorts and on the common historical subset. The last two columns isolate the input change on the stands shared by the historical and refreshed datasets.

| Saved model | Original full, error (stands) | Original ≥1 ha, error (838 stands) | Original paired, error (32 stands) | Refreshed paired, error (same 32 stands) |
| --- | ---: | ---: | ---: | ---: |
| EXP050 RF, 28 species | 42.74 pp (1,667) | 40.51 pp | 47.52 pp | 45.87 pp |
| EXP076 XGBoost, 28 species | 40.54 pp (1,667) | 38.48 pp | 42.99 pp | 39.27 pp |
| EXP076 XGBoost, seven groups | 40.16 pp (1,667) | **38.12 pp** | 43.02 pp | **39.13 pp** |
| EXP076 XGBoost, seven groups, trained on stands ≥1 ha | 38.79 pp (838) | 38.79 pp | 46.05 pp | 43.38 pp |

The refreshed inputs reduced reassignment error by 1.64–3.89 pp across the four models on the 32 shared stands. That small overlap supports a descriptive comparison for those stands. The broader refreshed sample includes more regions and a different mix of stands. On the original full cohort, height and soil reduced reassignment error for the 28-species XGBoost from 40.54 to 37.83 pp.

## Reproduction

Run `python outputs/analysis/sentinel2_drive_evaluation/benchmark_historical_s2.py` from the project root after generating the refreshed-export results. The script uses the historical prediction files to reconstruct each original test cohort and verifies the true labels and shares on the paired stands. Replaying the old composition models with their auxiliary inputs reproduced the historical predictions to within 0.000004 pp. The CSVs alongside this report include per-species results and stand predictions.
