"""Prepare Sentinel-2 data for dominant-species classification and optional composition regression."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


FEATURES = [
    f"{band}_{stat}"
    for band in (
        "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12",
        "NDVI", "NDRE", "NDMI", "NBR", "EVI", "CIRE",
    )
    for stat in ("mean", "median")
]
SPECIES = ["MA", "KS", "KU", "LV", "HB", "LM", "MUU"]
TARGETS = [f"pct_{species}" for species in SPECIES]
SPLITS = ("train", "val", "test")
WINDOW = pd.Timedelta(days=10)
DATASET_FILENAME = "sentinel2_10day_stand_species.npz"


def load_sentinel(path):
    metadata = ["id", "date_from", "date_to", "split", "subregion", "target"]
    data = pd.read_csv(
        path, compression=None, usecols=[*metadata, *FEATURES],
        dtype={**dict.fromkeys(metadata, "string"), **dict.fromkeys(FEATURES, "float64")},
    )
    if data.empty:
        raise ValueError("The Sentinel-2 input has no rows.")
    for column in metadata:
        data[column] = data[column].str.strip().replace("", pd.NA)
    if data[metadata].isna().any().any() or not data["split"].isin(SPLITS).all():
        raise ValueError("Sentinel rows require an ID, dates, subregion, split and species target.")
    if not data["target"].isin(SPECIES).all():
        unknown = sorted(set(data["target"]) - set(SPECIES))
        raise ValueError(f"Unknown dominant-species labels: {', '.join(unknown)}.")

    for column in ["date_from", "date_to"]:
        data[column] = pd.to_datetime(data[column], format="ISO8601", utc=True)
    starts = data["date_from"]
    calendar = pd.date_range(starts.min(), starts.max(), freq=WINDOW)
    if (
        not starts.isin(calendar).all()
        or not starts.eq(starts.dt.normalize()).all()
        or not (data["date_to"] - starts).eq(WINDOW).all()
    ):
        raise ValueError("Expected aligned ten-day Sentinel windows starting at UTC midnight.")

    input_rows = len(data)
    data = data.drop_duplicates()
    if data.duplicated(["id", "date_from"]).any():
        raise ValueError("Conflicting Sentinel rows share a stand ID and window start.")
    stands = data[["id", "split", "subregion", "target"]].drop_duplicates().set_index("id")
    if not stands.index.is_unique:
        raise ValueError("A Sentinel stand ID has multiple splits, subregions or dominant labels.")
    return data, stands.sort_index(), calendar, input_rows


def load_targets(stand_path, composition_path, sentinel_ids):
    register = pd.read_csv(stand_path, compression=None, usecols=["id"], dtype="string")
    register["id"] = register["id"].str.strip().replace("", pd.NA)
    if register["id"].isna().any() or register["id"].duplicated().any():
        raise ValueError("Forest Register stand IDs must be present and unique.")

    composition = pd.read_csv(
        composition_path, compression=None, dtype="string", keep_default_na=False,
        usecols=["sys_id", "eraldis_id", "rinne_kood", "puuliik_kood", "osakaal"],
    )
    first = composition.loc[composition["rinne_kood"].str.strip().eq("1")].copy()
    del composition
    for column in ["sys_id", "eraldis_id", "puuliik_kood", "osakaal"]:
        first[column] = first[column].str.strip().replace("", pd.NA)
    first["missing_record_id"] = first["sys_id"].isna()
    first["repeated_record_id"] = (
        first["sys_id"].notna() & first["sys_id"].duplicated(keep=False)
    )
    missing_stand_ids = int(first["eraldis_id"].isna().sum())
    matched_ids = sentinel_ids[sentinel_ids.isin(register["id"])]
    first = first.loc[first["eraldis_id"].isin(matched_ids)].copy()
    first["puuliik_kood"] = first["puuliik_kood"].str.upper()
    first["missing_species"] = first["puuliik_kood"].fillna("-").eq("-")
    first["share"] = pd.to_numeric(first["osakaal"], errors="coerce")
    first["invalid_share"] = ~first["share"].between(0, 100).fillna(False)

    issues = ["missing_record_id", "repeated_record_id", "missing_species", "invalid_share"]
    grouped = first.groupby("eraldis_id", sort=False)
    quality = grouped[issues].any()
    quality["first_layer_rows"] = grouped.size()
    quality["raw_total_pct"] = grouped["share"].sum(min_count=1)
    valid = quality["raw_total_pct"].eq(100).fillna(False) & ~quality[issues].any(axis=1)

    accepted = first.loc[first["eraldis_id"].isin(quality.index[valid])]
    species = accepted["puuliik_kood"].where(accepted["puuliik_kood"].isin(SPECIES), "MUU")
    targets = (
        accepted.groupby(["eraldis_id", species])["share"].sum()
        .unstack(fill_value=0)
        .reindex(columns=SPECIES, fill_value=0)
    )
    targets.columns = TARGETS

    quality["label_status"] = np.where(valid, "valid", "invalid_first_layer")
    quality = quality.reindex(sentinel_ids)
    quality["label_status"] = quality["label_status"].fillna("no_first_layer")
    quality.loc[~sentinel_ids.isin(matched_ids), "label_status"] = "no_register_stand"
    return targets, quality, missing_stand_ids


def example_stands(X, y_pct, has_composition, keep, window_start, observed):
    """Show five stands, including each split and missing composition when available."""
    by_split = keep.groupby("split", sort=False).head(1).index
    without_composition = keep.loc[~has_composition].index[:1]
    example_ids = by_split.append(without_composition).append(keep.index[:5]).unique()[:5]
    examples = []
    for row in keep.index.get_indexer(example_ids):
        window = np.flatnonzero(observed[row])[0]
        features = {}
        for name in ("B4_mean", "NDVI_mean"):
            value = X[row, window, FEATURES.index(name)]
            features[name] = round(float(value), 6) if np.isfinite(value) else None
        examples.append({
            "id": str(keep.index[row]),
            **keep.iloc[row][["split", "subregion", "target"]].to_dict(),
            "observed_windows": int(observed[row].sum()),
            "first_observed_window": window_start[window],
            "example_features": features,
            "composition_pct": (
                dict(zip(TARGETS, y_pct[row].tolist())) if has_composition[row] else None
            ),
        })
    return examples


def summarize(X, y_pct, has_composition, keep, window_start):
    present = np.isfinite(X)
    observed = present.any(axis=2)
    complete = present.all(axis=2)
    split_counts = pd.crosstab(keep["target"], keep["split"]).reindex(
        index=SPECIES, columns=SPLITS, fill_value=0,
    )
    majority = split_counts["train"].idxmax()
    report = {
        "dominant_species_by_split": split_counts.to_dict(orient="index"),
        "training_majority_species": majority,
        "majority_accuracy_by_split": (split_counts.loc[majority] / split_counts.sum()).to_dict(),
        "composition_by_split": keep.loc[has_composition, "split"].value_counts()
        .reindex(SPLITS, fill_value=0).to_dict(),
        "observed_windows_per_stand_percentiles": dict(zip(
            ("min", "p25", "median", "p75", "max"),
            np.percentile(observed.sum(axis=1), [0, 25, 50, 75, 100]).tolist(),
        )),
        "missing_feature_fraction": float(1 - present.mean()),
        "missing_feature_fraction_by_split": {
            split: float(1 - present[keep["split"].eq(split)].mean()) for split in SPLITS
        },
        "missing_fraction_by_feature": dict(zip(FEATURES, (1 - present.mean(axis=(0, 1))).tolist())),
        "stand_windows": {
            "complete": int(complete.sum()),
            "partially_observed": int((observed & ~complete).sum()),
            "empty": int((~observed).sum()),
        },
        "stands_with_observations_by_window": dict(zip(
            window_start.tolist(), observed.sum(axis=0).tolist(),
        )),
        "example_stands": example_stands(X, y_pct, has_composition, keep, window_start, observed),
    }
    if has_composition.any():
        pct = y_pct[has_composition]
        leaders = pct == pct.max(axis=1, keepdims=True)
        tied = leaders.sum(axis=1) > 1
        source_is_leader = (leaders & (keep.loc[has_composition, "target"].to_numpy()[:, None]
                                      == np.array(SPECIES))).any(axis=1)
        report["dominant_species_vs_composition"] = {
            "unique_leader_matches": int((~tied & source_is_leader).sum()),
            "unique_leader_differs": int((~tied & ~source_is_leader).sum()),
            "tied_leaders_include_source": int((tied & source_is_leader).sum()),
            "tied_leaders_exclude_source": int((tied & ~source_is_leader).sum()),
        }
    return report


def prepare(args, output_dir):
    data, stands, calendar, input_rows = load_sentinel(args.sentinel)
    stand_path = args.stands
    composition_path = args.composition
    if stand_path is None:
        targets = pd.DataFrame(columns=TARGETS, dtype=float)
        quality = pd.DataFrame({"label_status": "not_requested"}, index=stands.index)
        missing_stand_ids = None
    else:
        targets, quality, missing_stand_ids = load_targets(stand_path, composition_path, stands.index)
    features = data[FEATURES].to_numpy(dtype=np.float64, copy=True)
    invalid = np.isinf(features) | (np.abs(features) > np.finfo(np.float32).max)
    invalid_values = int(invalid.sum())
    features[invalid] = np.nan
    observed = np.isfinite(features).any(axis=1)
    counts = data.loc[observed].groupby("id").size()
    audit = stands.join(quality)
    audit["observed_windows"] = counts.reindex(audit.index, fill_value=0)
    audit["included"] = audit["observed_windows"].gt(0)
    audit["has_composition"] = audit["label_status"].eq("valid")
    keep = audit.loc[audit["included"]]
    missing_splits = set(SPLITS) - set(keep["split"])
    if missing_splits:
        raise ValueError(f"No usable stands in split(s): {', '.join(sorted(missing_splits))}.")

    row_indices = keep.index.get_indexer(data["id"])
    usable = observed & (row_indices >= 0)
    window_indices = calendar.get_indexer(data.loc[usable, "date_from"])
    X = np.full((len(keep), len(calendar), len(FEATURES)), np.nan, dtype=np.float32)
    X[row_indices[usable], window_indices] = features[usable]
    y_pct = targets.reindex(keep.index).to_numpy(dtype=np.float32, na_value=np.nan)
    has_composition = keep["has_composition"].to_numpy(dtype=bool)
    window_start = calendar.strftime("%Y-%m-%d").to_numpy(dtype=str)

    dataset_path = output_dir / DATASET_FILENAME
    np.savez_compressed(
        dataset_path, X=X, target=keep["target"].to_numpy(dtype=str),
        y_pct=y_pct, has_composition=has_composition, class_names=np.array(SPECIES),
        id=keep.index.to_numpy(dtype=str),
        split=keep["split"].to_numpy(dtype=str),
        subregion=keep["subregion"].to_numpy(dtype=str),
        window_start=window_start, feature_names=np.array(FEATURES),
        target_names=np.array(TARGETS),
    )
    audit.to_csv(output_dir / "stand_audit.csv", index_label="id")
    report = {
        "dataset_filename": dataset_path.name,
        "dataset_size_bytes": dataset_path.stat().st_size,
        "sentinel_input": args.sentinel.name,
        "stand_input": stand_path.name if stand_path else None,
        "composition_input": composition_path.name if composition_path else None,
        "sentinel_input_rows": input_rows,
        "duplicate_sentinel_rows_removed": input_rows - len(data),
        "nonfinite_or_out_of_range_features_set_missing": invalid_values,
        "sentinel_rows_without_features": int((~observed).sum()),
        "sentinel_stands": len(stands),
        "first_layer_rows_without_stand_id_in_register_export": missing_stand_ids,
        "label_status_counts": audit["label_status"].value_counts().to_dict(),
        "stands_without_features": int(audit["observed_windows"].eq(0).sum()),
        "valid_label_stands_without_features": int(
            (audit["label_status"].eq("valid") & audit["observed_windows"].eq(0)).sum()
        ),
        "included_by_split": keep["split"].value_counts().reindex(SPLITS).to_dict(),
        "included_by_subregion_and_split": pd.crosstab(keep["subregion"], keep["split"])
        .reindex(columns=SPLITS, fill_value=0).to_dict(orient="index"),
        "X_shape": list(X.shape),
        "window_start": window_start.tolist(),
        "feature_names": FEATURES,
        "target_names": TARGETS,
        **summarize(X, y_pct, has_composition, keep, window_start),
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report["included_by_split"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentinel", type=Path, required=True, help="Combined Sentinel-2 CSV")
    parser.add_argument("--stands", type=Path, help="Optional Forest Register stand CSV")
    parser.add_argument("--composition", type=Path, help="Optional Forest Register composition CSV")
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for the results")
    args = parser.parse_args()
    if (args.stands is None) != (args.composition is None):
        parser.error("--stands and --composition must be supplied together")
    if args.out_dir.exists():
        parser.error(f"output directory already exists: {args.out_dir}")

    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out_dir.parent) as work:
        staged = Path(work) / "result"
        staged.mkdir()
        counts = prepare(args, staged)
        staged.rename(args.out_dir)
    print(f"Wrote {args.out_dir / DATASET_FILENAME} with stands by split: {counts}")


if __name__ == "__main__":
    main()
