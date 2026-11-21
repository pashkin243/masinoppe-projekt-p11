"""Calculate forest-stand elevation features from the 10 m terrain model."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS

DTM = PATHS.external / "height" / "DTM_10m_eesti.tif"
OUTPUT = PATHS.intermediate / "stand_height_features.csv"


def elevation_stats(dtm, geometry):
    try:
        window = geometry_window(dtm, [geometry])
    except WindowError:
        return np.nan, np.nan

    elevation = dtm.read(1, window=window, masked=True)
    inside = geometry_mask(
        [geometry], elevation.shape, dtm.window_transform(window), invert=True
    )
    values = elevation[inside].compressed()
    if values.size == 0:
        return np.nan, np.nan
    return values.mean(dtype=np.float64), values.std(dtype=np.float64)


def main():
    stands = gpd.read_file(PATHS.processed / "final_split_clean.gpkg", columns=["id_left"])
    stands = stands.drop_duplicates("id_left")
    ids = stands["id_left"].astype("int64").astype(str)
    with rasterio.open(DTM) as dtm:
        stats = [elevation_stats(dtm, geometry) for geometry in stands.to_crs(dtm.crs).geometry]
    features = pd.DataFrame(stats, columns=["elevation_mean_m", "elevation_sd_m"])
    features.insert(0, "id", ids.to_numpy())
    features.to_csv(OUTPUT, index=False)
    print(f"Saved {len(features):,} stands to {OUTPUT}")


if __name__ == "__main__":
    main()
