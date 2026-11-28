"""Validate the 2022 elevation, canopy-height and soil feature tables.

Checks:
* one row per stand in the 2022 unique GeoPackage, no duplicate IDs;
* missing values per column, overall and per subregion;
* value ranges (elevation, canopy height, soil percentages);
* elevation and soil against the team's 86k-stand tables for the stands
  present in both (same polygons, same method: should match);
* canopy height against the old TreeSpecies canopy raster
  ``H_20_21_22_23.tif`` (Subregion 2 + 1 km) on the same stands;
* canopy height against stand age and development class from the register.

Writes ``analysis/metsaregister_2022/aux_features_validation.csv``
(long format: section, check, metric, value, severity, detail).
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window

REPO = Path(__file__).resolve().parents[1]
TS = Path(r"C:\Users\ADMIN\Documents\GitHub\TreeSpecies")
HEIGHT = REPO / "data/intermediate/metsaregister_2022_stand_height_features.parquet"
SOIL = REPO / "data/intermediate/metsaregister_2022_stand_soil_features.parquet"
OLD_HEIGHT = REPO / "data/intermediate/stand_height_features.csv"
OLD_SOIL = REPO / "data/intermediate/stand_soil_features.csv"
STANDS = TS / "data/processed/Metsaregister_2022_valid_unique.gpkg"
SPLIT = TS / "data/processed/Metsaregister_2022_valid_split.gpkg"
OLD_CANOPY = TS / "data/raw/H_20_21_22_23.tif"
OUT = REPO / "analysis/metsaregister_2022/aux_features_validation.csv"

rows: list[dict] = []


def add(section, check, metric, value, severity="info", detail=""):
    rows.append(dict(section=section, check=check, metric=metric, value=value,
                     severity=severity, detail=detail))
    print(f"{severity:8s} {section:10s} {check:28s} {metric:34s} {value}  {detail}")


def old_canopy_mean(src, geom):
    try:
        window = geometry_window(src, [geom])
    except WindowError:
        return np.nan
    a = src.read(1, window=window, masked=True)
    inside = geometry_mask([geom], a.shape, src.window_transform(window), invert=True)
    v = a[inside].compressed()
    v = v[np.isfinite(v) & (v < 1e30)]
    return float(v.mean()) if v.size else np.nan


def main():
    h = pd.read_parquet(HEIGHT).astype({"id": str})
    s = pd.read_parquet(SOIL).astype({"id": str})
    reg = gpd.read_file(STANDS, columns=["id", "keskm_vanus", "arengukl_kood", "pindala"])
    reg["id"] = pd.to_numeric(reg["id"]).astype("int64").astype(str)
    split = gpd.read_file(SPLIT, columns=["id", "subregion"], read_geometry=False)
    split["id"] = pd.to_numeric(split["id"]).astype("int64").astype(str)
    sub = split.drop_duplicates("id").set_index("id")["subregion"]

    # ---------------------------------------------------------- coverage
    ids = set(reg["id"])
    for name, df in [("height", h), ("soil", s)]:
        dup = int(df["id"].duplicated().sum())
        missing = len(ids - set(df["id"]))
        extra = len(set(df["id"]) - ids)
        sev = "failure" if dup or missing or extra else "ok"
        add("coverage", name, "rows", len(df), sev,
            f"duplicates {dup}, register stands missing {missing}, extra ids {extra}")
    m = reg.drop(columns="geometry").merge(h, on="id").merge(s, on="id")
    m["subregion"] = m["id"].map(sub).fillna("not in split")
    feat_cols = [c for c in h.columns if c != "id"] + [c for c in s.columns if c != "id"]
    for c in feat_cols:
        n = int(m[c].isna().sum())
        add("missing", c, "n_missing", n, "warning" if n else "ok", f"{100 * n / len(m):.3f} %")
    no_canopy = m["canopy_pixels"].fillna(0).eq(0)
    for r, g in m.groupby("subregion"):
        add("missing", f"by subregion: {r}", "elev / canopy / soil missing",
            f"{int(g.elevation_mean_m.isna().sum())} / {int(no_canopy[g.index].sum())} / "
            f"{int(g.dominant_soil_type.isna().sum())}", "info", f"n={len(g)}")
    tiny = m["pindala"] < 0.02
    add("missing", "elevation missing, area <0.02 ha", "n", int((m.elevation_mean_m.isna() & tiny).sum()),
        "info", "stands too small to contain a 10 m pixel centre")
    part = m["canopy_coverage_pct"].between(0, 99.999, inclusive="left") & m["canopy_pixels"].gt(0)
    add("missing", "canopy tiles partly cover stand", "n", int(part.sum()), "info")

    # ------------------------------------------------------------ ranges
    checks = {
        "elevation_mean_m": (-10, 330), "elevation_sd_m": (0, 60),
        "canopy_mean_m": (0, 60), "canopy_max_m": (0, 80), "canopy_p90_m": (0, 60),
        "canopy_cover_2m_pct": (0, 100), "canopy_coverage_pct": (0, 100 + 1e-9),
        "soil_coverage_pct": (0, 100 + 1e-6), "sand1": (0, 100), "silt1": (0, 100),
        "clay1": (0, 100), "soc1": (0, 100),
    }
    for c, (lo, hi) in checks.items():
        v = m[c].dropna()
        bad = int(((v < lo) | (v > hi)).sum())
        add("range", c, "outside [lo, hi]", bad, "failure" if bad else "ok",
            f"[{lo}, {hi}]; min {v.min():.3f}, median {v.median():.3f}, max {v.max():.3f}")
    has_tex = m[["sand1", "silt1", "clay1"]].notna().all(axis=1)
    tex = (m.loc[has_tex, ["sand1", "silt1", "clay1"]].sum(axis=1) - 100).abs()
    add("range", "sand+silt+clay = 100", "stands off by >0.5", int((tex > 0.5).sum()),
        "warning" if (tex > 0.5).any() else "ok",
        f"max |sum - 100| {tex.max():.2f}; stands without soil values are skipped")
    order = (m["canopy_p50_m"] <= m["canopy_p90_m"] + 1e-9) & (m["canopy_p90_m"] <= m["canopy_max_m"] + 1e-9)
    add("range", "canopy p50 <= p90 <= max", "violations", int((~order & m.canopy_max_m.notna()).sum()),
        "failure" if (~order & m.canopy_max_m.notna()).any() else "ok")
    add("range", "soil types", "n distinct", int(m.dominant_soil_type.nunique()), "info",
        ", ".join(m.dominant_soil_type.value_counts().head(8).index))

    # ------------------------------------------------------ vs team tables
    oh = pd.read_csv(OLD_HEIGHT, dtype={"id": str})
    os_ = pd.read_csv(OLD_SOIL, dtype={"id": str})
    j = oh.merge(h, on="id", suffixes=("_old", ""))
    add("vs_team", "elevation", "stands in both", len(j), "info")
    for c in ELEV:
        d = (j[c] - j[f"{c}_old"]).abs()
        nan_mismatch = int((j[c].isna() != j[f"{c}_old"].isna()).sum())
        # A few stands differ by millimetres: the team's DTM copy differs slightly
        # from the current download (their own script on the old polygons does not
        # reproduce their table either). Flag only differences above 5 cm.
        sev = "ok" if d.max() < 0.05 and nan_mismatch == 0 else "warning"
        add("vs_team", c, "max |diff| / NaN mismatches", f"{d.max():.2e} / {nan_mismatch}", sev,
            f"stands differing >1e-6: {int((d > 1e-6).sum())}, median of those "
            f"{d[d > 1e-6].median():.4f} m")
    j = os_.merge(s, on="id", suffixes=("_old", ""))
    add("vs_team", "soil", "stands in both", len(j), "info")
    same_type = (j["dominant_soil_type"] == j["dominant_soil_type_old"]) | (
        j["dominant_soil_type"].isna() & j["dominant_soil_type_old"].isna())
    add("vs_team", "dominant_soil_type", "share identical", round(float(same_type.mean()), 6),
        "ok" if same_type.mean() > 0.999 else "warning", f"differ: {int((~same_type).sum())}")
    for c in ["soil_coverage_pct", *SOILF]:
        d = (j[c] - j[f"{c}_old"]).abs()
        add("vs_team", c, "max |diff|", f"{d.max():.2e}", "ok" if d.max() < 1e-6 else "warning",
            f"stands differing >1e-6: {int((d > 1e-6).sum())}")

    # ------------------------------------------- vs old canopy raster (SR2)
    stands = gpd.read_file(STANDS, columns=["id"])
    stands["id"] = pd.to_numeric(stands["id"]).astype("int64").astype(str)
    with rasterio.open(OLD_CANOPY) as src:
        b = src.bounds
        cand = stands.cx[b.left:b.right, b.bottom:b.top]
        old = pd.Series([old_canopy_mean(src, g) for g in cand.geometry], index=cand["id"].to_numpy(),
                        name="old_canopy_mean")
    j = m.set_index("id").join(old, how="inner").dropna(subset=["old_canopy_mean", "canopy_mean_m"])
    j = j[j["canopy_coverage_pct"] >= 99.999]
    d = j["canopy_mean_m"] - j["old_canopy_mean"]
    r = np.corrcoef(j["canopy_mean_m"], j["old_canopy_mean"])[0, 1]
    add("vs_old_canopy", "mean height vs H_20_21_22_23", "stands / r / mean diff / MAE (m)",
        f"{len(j)} / {r:.4f} / {d.mean():+.3f} / {d.abs().mean():.3f}",
        "ok" if r > 0.95 else "warning", "new nDSM 5 m vs old 10 m canopy raster, same stands")

    # ------------------------------------------ vs register age and class
    # The register field ``korgus`` is not stand height (median 26-30 in every
    # development class, falling with age), so canopy height is checked against
    # stand age and development class instead.
    k = m.dropna(subset=["keskm_vanus", "canopy_p90_m"])
    k = k[k["canopy_coverage_pct"] >= 99.999]
    for c in ["canopy_mean_m", "canopy_p90_m"]:
        rr = np.corrcoef(k[c], k["keskm_vanus"])[0, 1]
        add("vs_register", f"{c} vs stand age", "stands / r", f"{len(k)} / {rr:.3f}", "info")
    for cl, g in m.groupby("arengukl_kood"):
        add("vs_register", f"development class {cl}", "stands / median age / median p90 / mean",
            f"{len(g)} / {g.keskm_vanus.median():.0f} / {g.canopy_p90_m.median():.1f} / "
            f"{g.canopy_mean_m.median():.1f}", "info")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    sev = pd.Series([r["severity"] for r in rows]).value_counts()
    print(f"\nwrote {OUT}\n{sev.to_string()}")


ELEV = ["elevation_mean_m", "elevation_sd_m"]
SOILF = ["sand1", "silt1", "clay1", "soc1"]

if __name__ == "__main__":
    sys.exit(main())
