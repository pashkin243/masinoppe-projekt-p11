# Elevation, canopy height and soil for the Metsaregister 2022 stands

Per-stand auxiliary features for all 703,502 stands in `Metsaregister_2022_valid_unique.gpkg`. Elevation and soil use the same method as the team's 86k-stand tables (`scripts/prepare_height_features.py`, `scripts/prepare_soil_features.py`). Canopy height is new.

## Outputs

| File | Columns |
|---|---|
| `data/intermediate/metsaregister_2022_stand_height_features.parquet` | `id`, `elevation_mean_m`, `elevation_sd_m`, `canopy_mean_m`, `canopy_sd_m`, `canopy_p50_m`, `canopy_p90_m`, `canopy_max_m`, `canopy_cover_2m_pct`, `canopy_pixels`, `canopy_coverage_pct` |
| `data/intermediate/metsaregister_2022_stand_soil_features.parquet` | `id`, `dominant_soil_type`, `soil_coverage_pct`, `sand1`, `silt1`, `clay1`, `soc1` |
| [`aux_features_validation.csv`](aux_features_validation.csv) | Validation checks (section, check, metric, value, severity, detail) |

The two feature tables are Parquet (zstd), 37 MB and 18 MB. Read them with `pandas.read_parquet`.

## Sources

Paths are the defaults in `scripts/prepare_stand_aux_features_2022.py`. Every path can be changed with a command-line flag.

| Layer | File | Source |
|---|---|---|
| Elevation | `TreeSpecies/data/external/height/DTM_10m_eesti.tif` | Maa- ja Ruumiamet, *Kogu Eesti DTM eraldusvõimega 10m* |
| Canopy height | `TreeSpecies/data/external/canopy_height/*_ndsm_5m.tif` (45,416 tiles, 1 km) | Maa- ja Ruumiamet, `ndsm_5m_2020-2023_kogu_Eesti.zip` |
| Soil | `TreeSpecies/data/external/EstSoil-EH_v1.2c.shp/` | EstSoil-EH v1.2c, Zenodo record 4291855 |

The nDSM zip uses Deflate64 compression, which Python's `zipfile` and some Windows unzip tools can't read. Extract it with 7-Zip.

## Definitions

- **Elevation:** mean and standard deviation of the 10 m DTM pixels whose centres fall inside the stand.
- **Canopy height:** statistics of the 5 m nDSM pixels whose centres fall inside the stand.
  - Computed: mean, standard deviation, median, 90th percentile, maximum, and the share of pixels at least 2 m high.
  - The nDSM stores heights below 2 m as 0, so 0 counts as a valid value.
  - `canopy_coverage_pct` is the share of the stand's pixels that fall on a tile.
- **Soil:** the EstSoil-EH polygons intersecting the stand.
  - Dominant soil type by overlap area.
  - Share of the stand covered by the soil map.
  - Area-weighted topsoil sand, silt, clay and organic carbon.

## Validation

0 failures. Run time is about 9 minutes on 14 processes: 4 for the rasters and 5 for soil.

**Coverage:**
- Both tables have exactly one row per register stand.
- Elevation is missing for 16 stands. They form one cluster in Subregion 8 near E 720 100, N 6 425 000, where the DTM has no data.
- Soil is missing for 891 stands (0.13 %) that the soil map doesn't cover.
- Canopy height is available for every stand. One stand is only partly covered by the tiles.

**Ranges:**
- All values fall within physical ranges.
- One stand's topsoil texture sums to 94.3 % instead of 100 %. The value comes from the soil map itself.

**Against the team's tables** (81,416 stands in both):
- Soil matches exactly: same dominant type, and other values within 1e-8.
- Elevation matches for all but 86 stands.
  - Those 86 differ by a median of 1.5 mm and at most 2.4 cm.
  - The team's own script doesn't reproduce its table for these stands, even on their original polygons. So the difference comes from a slightly different copy of the DTM, not from the method.

**Against the old TreeSpecies canopy raster** (`H_20_21_22_23.tif`, Subregion 2 only, 86,761 stands):
- Correlation with the new mean canopy height is 0.979.
- The old raster reads 3.3 m higher on average. Its values fall between the new mean and the new 90th percentile, so it was probably aggregated differently from 1 m to 10 m. The two are not interchangeable: models trained on the old raster need retraining.

**Against the register:**
- **`korgus` is not stand height.** Its median is 26–30 in every development class, including young stands, and it falls as age rises. It is not used.
- **Stand age:** canopy height correlates with age (r = 0.58 for mean height).
- **Development class:** median 90th-percentile height rises in the expected order: 12.0 m (N), 12.7 m (L), 16.9 m (K), 19.8 m (V), 22.2 m (Y).
- **Bare and young stands:** classes A and S still show a 15 m 90th percentile. The nDSM was recorded 2020–2023, before some of these stands were cut, and stand edges add tall neighbouring trees.

## Re-running

```bash
python scripts/prepare_stand_aux_features_2022.py                 # rasters and soil
python scripts/prepare_stand_aux_features_2022.py --steps soil    # one step only
python scripts/validate_stand_aux_features_2022.py
```
