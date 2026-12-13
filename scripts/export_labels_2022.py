"""Export one shared label and split table for the Metsaregister 2022 stands.

Every model (XGBoost, neural networks, ensembles) should read its labels and
train/val/test assignment from this one file, so that all scores are computed
on the same stands. Labels follow scripts/predict_2022_best_models.py: layer
'1' composition if it sums to 100, else layer '-', species pooled into
HB KS KU LM LV MA MUU, dominant = largest share, single-species = dominant
share >= 80 %.

Writes data/intermediate/metsaregister_2022_labels.parquet (one row per stand).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_2022_best_models import PURE_THRESHOLD, SPECIES_7, TREESPECIES, load_labels  # noqa: E402

COLUMNS = ["id", "subregion", "dataset_split", "pindala", "keskm_vanus", "arengukl_kood", "peapuuliik_kood"]


def build(split_path: Path, composition: Path) -> pd.DataFrame:
    meta = pyogrio.read_dataframe(split_path, read_geometry=False, columns=COLUMNS)
    meta["id"] = pd.to_numeric(meta["id"]).astype(np.int64)
    if meta["id"].duplicated().any():
        raise ValueError("split GeoPackage has duplicate stand ids")
    shares, layer, n_species = load_labels(composition, meta["id"])
    meta = meta.join(shares, on="id")
    meta["label_layer"] = layer.reindex(meta["id"]).to_numpy()
    meta["n_species_records"] = n_species.reindex(meta["id"]).to_numpy()
    Y = meta[SPECIES_7].to_numpy(dtype=np.float32)
    meta["has_label"] = np.isfinite(Y).all(1) & (np.nan_to_num(Y).sum(1).round() == 100)
    dom = np.nan_to_num(Y, nan=-1).argmax(1)
    meta["dominant"] = np.where(meta["has_label"], np.array(SPECIES_7, dtype=object)[dom], None)
    meta["dominant_share"] = np.where(meta["has_label"], np.nan_to_num(Y, nan=-1).max(1), np.nan)
    meta["stand_type"] = np.where(meta["dominant_share"] >= PURE_THRESHOLD, "single", "mixed")
    meta.loc[~meta["has_label"], "stand_type"] = None
    meta["n_groups_present"] = (np.nan_to_num(Y) > 0).sum(1)
    # Six-class label without MUU: the largest of the six main species, so a
    # stand dominated by other species gets its largest main species instead.
    # Stands with no main species at all (pure MUU) get no six-class label.
    Y6 = np.nan_to_num(Y[:, :6])
    has6 = meta["has_label"].to_numpy() & (Y6.sum(1) > 0)
    meta["dominant6"] = np.where(has6, np.array(SPECIES_7[:6], dtype=object)[Y6.argmax(1)], None)
    meta["dominant6_share"] = np.where(has6, Y6.max(1), np.nan)
    # Ten-class label: the six main species plus the four most common minor
    # species as their own classes (willow RE, oak TA, ash SA, maple VA). The
    # label is the largest single species among these ten; stands where none
    # of the ten grows get no ten-class label.
    extra = extra_species_shares(composition, meta["id"], layer, EXTRA_SPECIES)
    meta = meta.join(extra, on="id")
    meta[[f"share_{c}" for c in EXTRA_SPECIES]] = meta[[f"share_{c}" for c in EXTRA_SPECIES]].fillna(0)
    Y10 = np.column_stack([Y6, meta[[f"share_{c}" for c in EXTRA_SPECIES]].to_numpy(np.float32)])
    has10 = meta["has_label"].to_numpy() & (Y10.sum(1) > 0)
    meta["dominant10"] = np.where(has10, np.array(SPECIES_10, dtype=object)[Y10.argmax(1)], None)
    meta["dominant10_share"] = np.where(has10, Y10.max(1), np.nan)
    return meta


EXTRA_SPECIES = ["RE", "SA", "TA", "VA"]
SPECIES_10 = SPECIES_7[:6] + EXTRA_SPECIES


def extra_species_shares(path, ids, layer, codes):
    """Share (%) of each species in `codes` per stand, from the same layer as the 7-group labels."""
    use = layer[layer != ""]
    parts = []
    for chunk in pd.read_csv(path, usecols=["eraldis_id", "rinne_kood", "puuliik_kood", "osakaal"],
                             dtype={"eraldis_id": "string", "rinne_kood": "string", "puuliik_kood": "string"},
                             chunksize=2_000_000):
        chunk = chunk[chunk["puuliik_kood"].isin(codes)]
        chunk = chunk.assign(id=pd.to_numeric(chunk["eraldis_id"], errors="coerce"))
        chunk = chunk[chunk["id"].isin(use.index)]
        chunk = chunk[chunk["rinne_kood"].to_numpy() == use.reindex(chunk["id"]).to_numpy()]
        parts.append(chunk[["id", "puuliik_kood", "osakaal"]])
    c = pd.concat(parts)
    c["id"] = c["id"].astype(np.int64)
    s = c.pivot_table(index="id", columns="puuliik_kood", values="osakaal", aggfunc="sum", fill_value=0)
    return s.reindex(columns=codes, fill_value=0).add_prefix("share_").astype("float32")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", type=Path, default=TREESPECIES / "data/processed/Metsaregister_2022_valid_split.gpkg")
    ap.add_argument("--composition", type=Path,
                    default=TREESPECIES / "data/intermediate/Metsaregister_Eraldise_Koosseisud.csv")
    ap.add_argument("--out", type=Path, default=Path("data/intermediate/metsaregister_2022_labels.parquet"))
    args = ap.parse_args()
    meta = build(args.split, args.composition)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(args.out, index=False, compression="zstd")
    print(f"wrote {args.out}: {len(meta):,} stands, labelled {int(meta.has_label.sum()):,}")
    print(meta.groupby("dataset_split").agg(stands=("id", "size"), labelled=("has_label", "sum")).to_string())


if __name__ == "__main__":
    main()
