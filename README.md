# masinoppe-projekt-p11

Tree species / stand composition from Sentinel-2 time series for Estonian
forest stands (Metsaregister).

## Documentation

| Document | Content |
| --- | --- |
| [setup.MD](setup.MD) | Python 3.14 venv and requirements |
| [SENTINEL2_AWS_DOWNLOAD.md](SENTINEL2_AWS_DOWNLOAD.md) | Downloading per-stand Sentinel-2 statistics from AWS (`scripts/download_sentinel2_aws.py`), resuming, team coverage workflow |
| [MERGING_SENTINEL2.md](MERGING_SENTINEL2.md) | Combining team members' measurement CSVs |
| [METSAREGISTER_2022_PIPELINE.md](METSAREGISTER_2022_PIPELINE.md) | All 2022+ Metsaregister stands: download, duplicate handling, subregion split, Sentinel-2 download and merge |
| [sentinel2_stand_species_dataset.md](sentinel2_stand_species_dataset.md) | Stand species dataset built from the downloads, PCA inputs, model training |
| [analysis/HANDOFF.md](analysis/HANDOFF.md) | Benchmark reports |

`checkpoint.txt` describes the earlier CDSE Statistical API downloader
(`scripts/download_sentinel2_10day_statistical.py`), which has been replaced by
the AWS downloader.

## Scripts

| Script | Purpose |
| --- | --- |
| `scripts/download_sentinel2_aws.py` | Sentinel-2 10-day statistics per stand (2025) |
| `scripts/merge_sentinel2.py` | Merge measurement CSVs from several team members |
| `scripts/download_metsaregister_eraldis_element.py` | Metsaregister composition records |
| `scripts/download_metsaregister_valid_eraldis.py` | 2022+ stand polygons with complete composition |
| `scripts/build_metsaregister_sentinel2_splits.py` | Unique and subregion-split GeoPackages |
| `scripts/merge_sentinel2_stats_to_split.py` | Attach downloaded statistics to the split |
| `scripts/csv_to_parquet.py` | Compress a large statistics CSV to Parquet for sharing |

Large data files are not in git; see the data tables in the documents above.
