"""Build one EstSoil-EH feature row per forest stand."""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS

SOIL_TYPE = "est_soilty"
SOIL_FIELDS = ["sand1", "silt1", "clay1", "soc1"]
SOIL_FILE = "EstSoil-EH_v1.2c.shp"
BATCH_SIZE = 2_000


def main():
    stands = gpd.read_file(PATHS.processed / "final_split_clean.gpkg", columns=["id_left"])
    stands = stands[["id_left", "geometry"]].drop_duplicates().to_crs(3301)
    ids = stands["id_left"]
    if ids.isna().any() or not ids.is_unique or not ids.eq(ids.round()).all():
        raise ValueError("Expected one polygon per stand with an integer-valued ID.")
    stands["id"] = ids.astype("int64").astype(str)
    stands = stands[["id", "geometry"]]

    soil = gpd.read_file(
        PATHS.external / SOIL_FILE / SOIL_FILE, columns=[SOIL_TYPE, *SOIL_FIELDS]
    ).to_crs(stands.crs)

    results = []
    for start in range(0, len(stands), BATCH_SIZE):
        batch = stands.iloc[start:start + BATCH_SIZE]
        stand_area = batch.set_index("id").geometry.area
        if not stand_area.gt(0).all():
            raise ValueError("Every stand must have a positive area.")

        min_x, min_y, max_x, max_y = batch.total_bounds
        candidates = soil.cx[min_x:max_x, min_y:max_y]
        intersection = gpd.overlay(batch, candidates, how="intersection", keep_geom_type=True)
        intersection["overlap_m2"] = intersection.geometry.area
        intersection = intersection.loc[intersection["overlap_m2"] > 0]

        area_by_type = intersection.groupby(["id", SOIL_TYPE], as_index=False)["overlap_m2"].sum()
        dominant = (
            area_by_type.sort_values(["overlap_m2", SOIL_TYPE], ascending=[False, True])
            .drop_duplicates(subset="id")
            .set_index("id")[SOIL_TYPE]
            .rename("dominant_soil_type")
        )
        covered_area = intersection.groupby("id")["overlap_m2"].sum()
        coverage = 100 * covered_area.reindex(stand_area.index, fill_value=0) / stand_area
        if not coverage.between(0, 100 + 1e-6).all():
            raise ValueError("Soil coverage exceeds the stand area. Check for overlapping soil polygons.")

        features = coverage.clip(upper=100).rename("soil_coverage_pct").to_frame().join(dominant)
        for field in SOIL_FIELDS:
            # Use only the intersecting area with a recorded value for this field.
            valid = intersection.loc[intersection[field].notna()]
            weights = valid.groupby("id")["overlap_m2"].sum()
            weighted_values = (valid[field] * valid["overlap_m2"]).groupby(valid["id"]).sum()
            features[field] = weighted_values / weights
        results.append(features)

    soil_features = pd.concat(results).reset_index()
    soil_features = soil_features[["id", "dominant_soil_type", "soil_coverage_pct", *SOIL_FIELDS]]
    output = PATHS.intermediate / "stand_soil_features.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    soil_features.to_csv(output, index=False)
    print(f"Saved {len(soil_features):,} stands to {output}")


if __name__ == "__main__":
    main()
