# Tree species benchmark handoff

## Start here

| Report | Data | What to look for |
| --- | --- | --- |
| [Historical Sentinel-2 benchmark](historical_s2_report.md) | Original 2025 Subregion 2 downloads | Start with the original scores without height and soil. The paired columns compare old and refreshed inputs on the same stands. |
| [Estonia evaluation](estonia_report.md) | Refreshed 2025 Sentinel-2 export, with test stands in Subregions 1–4 | Compare the saved-model scores with available height and soil, Sentinel-2 alone, and the PCA refits. |
| [Local neural-network experiments](temporal_nn_benchmarks.md) | Original 2025 cohort, with 41,974 stands in the matched feature comparison | CNN, GRU, Transformer and fixed-ensemble results; Transformer leads on macro F1. |

Both downloads cover the 2025 season. Subregion 5 has training observations only, and the refreshed export has no observations in Subregions 6–8. See the [coverage table](estonia_coverage.csv), [dominant-species breakdown](estonia_dominant_by_species.csv), and [composition breakdown](estonia_composition_by_species.csv).

For dominant species, higher accuracy and macro F1 are better. For species percentages, lower reassignment error is better. A 26.81 percentage-point error means an average of 26.81% of a stand's predicted composition would need to move between species to match the registry. The PCA refits use the same test stands shown in the comparison and a larger training set. The difference in scores reflects both changes.

## Supporting results

The [Sentinel-2 PCA benchmark](pca_benchmark/sentinel2_pca_benchmark.md) shows the full and matched test cohorts, with regional scores, per-species results, and dataset fingerprints in the same folder. The [refreshed composition summary](estonia_composition_summary.csv) includes area-weighted error and largest-share accuracy for the saved models.

## Reproducing the results

The benchmarks ran in TreeSpecies, where the evaluation scripts, saved models, and local data are available. The companion project contains the reports and aggregate tables for review.
