# Dominant tree species prediction with soil and elevation features

Run the commands from the project root in a Python environment with
`geopandas`, `rasterio`, `numpy`, `pandas`, `scikit-learn`, `xgboost` and `PyYAML`.

## Inputs

- `data/processed/final_split_clean.gpkg` contains forest stand boundaries.
- `data/intermediate/sentinel2_10day_stand_species.npz` contains Sentinel‑2 time series, stand IDs, dominant species labels and split assignments.

### External data downloads

Download these source layers separately and keep them in your local checkout.
The paths below are relative to the project root.

- **EstSoil‑EH v1.2c.** Follow the download link on the University of Tartu dataset page. On Zenodo, download `EstSoil-EH_v1.2c.shp.zip` and extract the Shapefile and its companion files into `data/external/EstSoil-EH_v1.2c.shp/`. The expected file is `data/external/EstSoil-EH_v1.2c.shp/EstSoil-EH_v1.2c.shp`. [University of Tartu dataset page](https://landscape-geoinformatics.ut.ee/ee/datasets/estsoil-eh/) · [Zenodo v1.2c download](https://zenodo.org/records/4291855)
- **Estonia 10 m digital terrain model.** On the Maa- ja Ruumiamet download page, select **Kogu Eesti DTM eraldusvõimega 10m (GeoTIFF)**. Extract the download and place the raster at `data/external/height/DTM_10m_eesti.tif`. [Maa- ja Ruumiamet elevation data downloads](https://geoportaal.maaruum.ee/est/ruumiandmed/korgusandmed/laadi-korgusandmed-alla-p614.html)

## Run order

```bash
python scripts/prepare_soil_features.py
python scripts/prepare_height_features.py
python scripts/train_soil.py
python scripts/train_height.py
```

| Script | What it does | Output |
|---|---|---|
| [prepare_soil_features.py](../scripts/prepare_soil_features.py) | Intersects soil polygons with stand boundaries. Calculates the dominant soil type, soil map coverage and area-weighted means for `sand1`, `silt1`, `clay1` and `soc1`. | `data/intermediate/stand_soil_features.csv` |
| [prepare_height_features.py](../scripts/prepare_height_features.py) | Calculates the mean and standard deviation of elevation from 10 m pixels whose centers fall inside each stand. | `data/intermediate/stand_height_features.csv` |
| [train_soil.py](../scripts/train_soil.py) | Joins Sentinel‑2 and soil features by stand ID and trains XGBoost classifiers with and without PCA. | [Soil experiment results](soil_benchmark_with_soil.csv) |
| [train_height.py](../scripts/train_height.py) | Joins Sentinel‑2 with elevation features by stand ID, then repeats with soil features added. Trains both variants with and without PCA. | [Elevation experiment results](height_benchmark.csv) |

If the feature CSVs already exist and their source layers have stayed the same,
run the training scripts directly. The elevation training script uses both
feature CSVs.

The training scripts combine each experiment's input features before calling
the shared PCA function in [pca_analysis.py](../scripts/pca_analysis.py). Missing-value
imputation, standardization and PCA are fitted on the training split. PCA retains
at least 95% of training variance. The transformed features are saved under
`data/processed/` in separate NPZ files ending in `soil_pca`, `height_pca` and
`height_soil_pca`. Run `python scripts/pca_analysis.py` to compute PCA on
Sentinel‑2 features alone.

## Validation results

| Features | PCA components | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Sentinel‑2 + soil | — | 86.30% | 0.661 |
| Sentinel‑2 + soil, PCA | 175 | 79.03% | 0.573 |
| Sentinel‑2 + elevation | — | 85.29% | 0.653 |
| Sentinel‑2 + elevation, PCA | 95 | 76.35% | 0.547 |
| **Sentinel‑2 + elevation + soil** | — | **86.72%** | **0.666** |
| Sentinel‑2 + elevation + soil, PCA | 176 | 78.53% | 0.568 |

Accuracy is the share of validation stands whose dominant species was predicted
correctly. Macro F1 gives each species class equal weight. The model with
Sentinel‑2, elevation and soil features without PCA had the highest validation
scores. The test split is reserved for final evaluation.
