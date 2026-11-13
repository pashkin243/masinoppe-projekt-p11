# Sentinel-2 PCA benchmark

The companion project's PCA dataset contains 44,083 stands and 94 components. Its preprocessing was fitted on the 32,281 supplied training stands. It removed 64 empty input columns, median-filled and standardized the other 1,088, and retained 95.09% of training variance. A spot check reproduced the supplied PCA features from the original tensor.

Each model variant was refitted on the PCA components using the supplied train and validation stands for the final fit. The training recipes retain the saved estimator settings, including the dominant-species hierarchy, balancing, and oversampling. Height and soil were absent. The same clearcut exclusion used in prior runs was applied to estimator fit and test sets. The supplied PCA itself predates that filter.

The holdout covers Subregions 1–4. The PCA fits used 37,368 stands for dominant species and 32,626 valid first-layer targets for composition. The seven-group targets were checked against the supplied NPZ. For the detailed variants, the original 28 individual species shares came from the cleaned Forest Register joined by stand ID. Every usable composition stand was at least 1 ha, so both seven-group variants used identical data.

The matched columns use the exact test stands from the previous Sentinel-2-only benchmark. The previous benchmark evaluated models fitted on older Subregion 2 data, while this run refits on a larger, multi-region dataset. The comparison measures the combined change in features and training population.

## Dominant species

Cells give accuracy / macro F1. There are 6,056 test stands in the full PCA cohort and 6,052 in the matched cohort. The additional four were excluded from the prior saved-model evaluation because they appeared in the historical fit inputs.

| Model | PCA, full | PCA, matched | Previous saved model, matched |
| --- | ---: | ---: | ---: |
| EXP038 | 83.4% / 0.610 | 83.4% / 0.610 | 80.3% / 0.585 |
| EXP032 | 79.5% / 0.551 | 79.6% / 0.552 | 78.8% / 0.518 |
| STEP1 spectral RF | 79.9% / 0.554 | 79.9% / 0.554 | 78.6% / 0.537 |

EXP038 led all three classifiers. On the matched cohort, its accuracy rose by 3.1 percentage points and macro F1 by 0.025. It gained accuracy in Subregions 1, 3, and 4, while Subregion 2 fell from 82.3% to 80.0%. All three PCA classifiers missed the 13 test stands labeled MUU.


## Species percentages

Cells give reassignment error in percentage points / accuracy for the largest recorded share, excluding ties. Reassignment error is half the summed absolute species-share errors. The full PCA cohort has 5,337 stands and the matched cohort has 5,083. The extra 254 valid stands were in historical composition fit inputs.

| Model | PCA, full | PCA, matched | Previous saved model, matched |
| --- | ---: | ---: | ---: |
| EXP050 RF 28 species | 29.37 / 81.0% | 29.44 / 80.9% | 42.46 / 76.6% |
| EXP076 XGB 28 species | 26.74 / 85.1% | 26.81 / 85.0% | 42.80 / 80.3% |
| EXP076 XGB 7 groups | 26.63 / 85.1% | 26.71 / 85.0% | 42.48 / 80.3% |
| EXP076 XGB 7 groups min 1 ha | 26.63 / 85.1% | 26.71 / 85.0% | 43.48 / 75.1% |

| Model | PCA full area-weighted error (pp) | PCA full error after pooling to seven groups (pp) | Mean-training composition baseline (pp) |
| --- | ---: | ---: | ---: |
| EXP050 RF 28 species | 26.16 | 29.32 | 65.66 |
| EXP076 XGB 28 species | 23.83 | 26.68 | 65.66 |
| EXP076 XGB 7 groups | 23.73 | 26.63 | 65.63 |
| EXP076 XGB 7 groups min 1 ha | 23.73 | 26.63 | 65.63 |

## Results by region and species

- [Dominant species by region and model](pca_dominant_summary.csv)
- [Dominant species precision, recall and support](pca_dominant_by_species.csv)
- [Composition by region and model](pca_composition_summary.csv)
- [Share error by species, including errors where present](pca_composition_by_species.csv)
- [Classifier cohort and dataset fingerprint](pca_dominant_audit.json)
- [Composition cohort and dataset fingerprint](pca_composition_audit.json)
