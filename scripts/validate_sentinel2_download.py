"""Validate the completed Metsaregister 2022 Sentinel-2 (AWS) download.

Read-only: no data is downloaded and no input file is modified. Nothing is
filtered; every stand and interval is reported.

Inputs (defaults match METSAREGISTER_2022_PIPELINE.md):
  * unique / split GeoPackages (TreeSpecies data/processed)
  * the AWS statistics CSVs, in merge order (first file containing a stand wins)
  * per-group audit JSONs (valid_pixels / polygon_cells / candidate_scenes per
    stand and window; the download CSVs have no dataMask column)
  * the merged split CSV / Parquet

Outputs:
  analysis/metsaregister_2022/sentinel2_download_validation_summary.csv  (aggregate counts, committed)
  analysis/metsaregister_2022/sentinel2_download_validation_files.csv    (inventory of each input file)
  outputs/metsaregister_2022/sentinel2_download_validation.csv           (one row per stand, not in git)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pyogrio

RANDOM_STATE = 42
TREESPECIES = Path(r"C:\Users\ADMIN\Documents\GitHub\TreeSpecies")
BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
INDICES = ["NDVI", "NDRE", "NDMI", "NBR", "EVI", "CIRE"]
NAMES = BANDS + INDICES
VALUE_COLS = [f"{n}_{s}" for n in NAMES for s in ("mean", "median")]
REQUIRED = ["id", "date_from", "date_to"] + VALUE_COLS
NORMALIZED = {"NDVI", "NDRE", "NDMI", "NBR"}
# Hard bounds (impossible values) and soft bounds (physically unusual).
HARD = {**{b: (0.0, np.inf) for b in BANDS}, **{i: (-1.0, 1.0) for i in NORMALIZED},
        "CIRE": (-1.0, np.inf), "EVI": (-np.inf, np.inf)}
SOFT = {**{b: (0.0, 1.0) for b in BANDS}, **{i: (-1.0, 1.0) for i in NORMALIZED},
        "CIRE": (-1.0, 20.0), "EVI": (-1.0, 2.5)}


def windows(year=2025):
    start, end = date(year, 1, 1), date(year, 12, 31)
    out = []
    while start < end:
        nxt = min(start + timedelta(days=10), end)
        out.append((start.isoformat(), nxt.isoformat()))
        start = nxt
    return out


WINDOWS = windows()
N_WIN = len(WINDOWS)
WIN_INDEX = {s: i for i, (s, _) in enumerate(WINDOWS)}
WIN_END = {s: e for s, e in WINDOWS}


def to_int_id(values) -> np.ndarray:
    arr = np.asarray(pd.to_numeric(pd.Series(values), errors="coerce"), dtype="float64")
    out = np.full(arr.shape, -1, dtype=np.int64)
    ok = np.isfinite(arr) & (arr == np.round(arr))
    out[ok] = arr[ok].astype(np.int64)
    return out


class ColumnStats:
    def __init__(self):
        self.s = {c: dict(null=0, nan=0, posinf=0, neginf=0, non_numeric=0, hard_out=0,
                          soft_out=0, min=np.inf, max=-np.inf) for c in VALUE_COLS}

    def add(self, col, null, arr, non_numeric=0):
        d = self.s[col]
        name = col.rsplit("_", 1)[0]
        d["null"] += null
        nan = np.isnan(arr)
        d["nan"] += int(nan.sum()) - null
        d["posinf"] += int(np.isposinf(arr).sum())
        d["neginf"] += int(np.isneginf(arr).sum())
        d["non_numeric"] += non_numeric
        fin = arr[np.isfinite(arr)]
        if fin.size:
            d["min"] = min(d["min"], float(fin.min()))
            d["max"] = max(d["max"], float(fin.max()))
            lo, hi = HARD[name]
            d["hard_out"] += int(((fin < lo) | (fin > hi)).sum())
            lo, hi = SOFT[name]
            d["soft_out"] += int(((fin < lo) | (fin > hi)).sum())


def scan_table_batches(batches, label, stats: ColumnStats, labels=False):
    """Per-row flags from record batches. Returns dict of numpy arrays."""
    parts = {k: [] for k in ("id", "win", "bad_date", "all_null", "partial_null", "inf",
                             "hard_out", "soft_out", "hash", "subregion", "split")}
    dmin, dmax, rows = None, None, 0
    for batch in batches:
        n = batch.num_rows
        rows += n
        names = batch.schema.names
        parts["id"].append(to_int_id(batch.column(names.index("id")).to_numpy(zero_copy_only=False)))
        dfrom = pc.utf8_slice_codeunits(batch.column(names.index("date_from")), 0, 10).to_pandas()
        dto = pc.utf8_slice_codeunits(batch.column(names.index("date_to")), 0, 10).to_pandas()
        win = dfrom.map(WIN_INDEX).fillna(-1).astype(np.int8).to_numpy()
        expected_to = dfrom.map(WIN_END)
        parts["win"].append(win)
        parts["bad_date"].append(((win < 0) | (dto != expected_to).fillna(True)).to_numpy(dtype=bool))
        for s in (dfrom, dto):
            s = s.dropna()
            if len(s):
                dmin = min(dmin or s.min(), s.min())
                dmax = max(dmax or s.max(), s.max())
        nulls = np.zeros(n, dtype=np.int16)
        inf = np.zeros(n, dtype=bool)
        hard = np.zeros(n, dtype=bool)
        soft = np.zeros(n, dtype=bool)
        cols = {}
        for col in VALUE_COLS:
            raw = batch.column(names.index(col))
            non_numeric = 0
            if pa.types.is_string(raw.type) or pa.types.is_large_string(raw.type):
                s = pd.Series(raw.to_pylist(), dtype="object")
                num = pd.to_numeric(s, errors="coerce")
                non_numeric = int((num.isna() & s.notna() & (s != "")).sum())
                arr = num.to_numpy(dtype="float64")
                null = int((s.isna() | (s == "")).sum())
                isnull = (s.isna() | (s == "")).to_numpy()
            else:
                null = raw.null_count
                isnull = raw.is_null().to_numpy(zero_copy_only=False)
                arr = raw.cast(pa.float64()).to_numpy(zero_copy_only=False).astype("float64")
            stats.add(col, null, arr, non_numeric)
            cols[col] = arr
            nulls += (isnull | np.isnan(arr)).astype(np.int16)
            inf |= np.isinf(arr)
            name = col.rsplit("_", 1)[0]
            with np.errstate(invalid="ignore"):
                lo, hi = HARD[name]
                hard |= np.isfinite(arr) & ((arr < lo) | (arr > hi))
                lo, hi = SOFT[name]
                soft |= np.isfinite(arr) & ((arr < lo) | (arr > hi))
        parts["all_null"].append(nulls == len(VALUE_COLS))
        parts["partial_null"].append((nulls > 0) & (nulls < len(VALUE_COLS)))
        parts["inf"].append(inf)
        parts["hard_out"].append(hard)
        parts["soft_out"].append(soft)
        # float32 hash: pyarrow and pandas CSV parsers can differ in the last float64 bit
        parts["hash"].append(pd.util.hash_pandas_object(
            pd.DataFrame({c: v.astype("float32") for c, v in cols.items()}), index=False).to_numpy())
        for extra in ("subregion", "split"):
            if labels and extra in names:
                parts[extra].append(batch.column(names.index(extra)).to_pandas().to_numpy(dtype=object))
        print(f"  {label}: {rows:,} rows", end="\r", flush=True)
    print()
    out = {k: (np.concatenate(v) if v else None) for k, v in parts.items()}
    out["rows"], out["date_min"], out["date_max"] = rows, dmin, dmax
    return out


def collect_values(batches, keyset):
    out = []
    for batch in batches:
        names = batch.schema.names
        ids = to_int_id(batch.column(names.index("id")).to_numpy(zero_copy_only=False))
        win = pc.utf8_slice_codeunits(batch.column(names.index("date_from")), 0, 10).to_pandas().map(WIN_INDEX)
        key = ids * 64 + win.fillna(-1).astype(np.int64).to_numpy()
        m = np.asarray(keyset.get_indexer(key) >= 0)
        if m.any():
            idxs = pa.array(np.flatnonzero(m))
            frame = {"key": key[m]}
            for c in VALUE_COLS:
                frame[c] = batch.column(names.index(c)).take(idxs).cast(pa.float64()).to_numpy(zero_copy_only=False)
            out.append(pd.DataFrame(frame))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["key"] + VALUE_COLS)


def csv_batches(path, header, numeric=True):
    types = {"id": pa.string(), "date_from": pa.string(), "date_to": pa.string(),
             "target": pa.string(), "split": pa.string(), "subregion": pa.string()}
    for c in VALUE_COLS:
        types[c] = pa.float64() if numeric else pa.string()
    types = {k: v for k, v in types.items() if k in header}
    reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=64 << 20),
                            convert_options=pacsv.ConvertOptions(column_types=types,
                                                                 include_columns=[c for c in header if c in types]))
    yield from reader


def scan_csv(path: Path, label):
    header = path.open(encoding="utf-8").readline().strip().split(",")
    stats = ColumnStats()
    numeric_ok = True
    try:
        res = scan_table_batches(csv_batches(path, header, True), label, stats)
    except pa.ArrowInvalid as exc:
        print(f"  {label}: numeric parse failed ({exc}); re-reading as text")
        numeric_ok = False
        stats = ColumnStats()
        res = scan_table_batches(csv_batches(path, header, False), label, stats)
    res.update(header=header, stats=stats, numeric_ok=numeric_ok)
    return res


def read_group_audits(args):
    run_code, group_dir = args
    group_dir = Path(group_dir)
    ids, wins, cells, valid, cand = [], [], [], [], []
    for s, _ in WINDOWS:
        p = group_dir / f"{s}.json"
        if not p.exists():
            continue
        with p.open("rb") as f:
            item = json.load(f)
        w = WIN_INDEX[s]
        for a in item.get("audits", []):
            ids.append(a["id"])
            wins.append(w)
            cells.append(a["polygon_cells"])
            valid.append(a["valid_pixels"])
            cand.append(a["candidate_scenes"])
    done = group_dir / "done.json"
    done_rows = json.loads(done.read_text(encoding="utf-8"))["rows"] if done.exists() else None
    return (run_code, group_dir.name, done.exists(), done_rows,
            to_int_id(ids), np.asarray(wins, np.int8), np.asarray(cells, np.int32),
            np.asarray(valid, np.int32), np.asarray(cand, np.int16))


class Summary:
    def __init__(self):
        self.rows = []

    def add(self, section, check, metric, value, severity="info", detail=""):
        self.rows.append(dict(section=section, check=check, metric=metric, value=value,
                              severity=severity, detail=detail))

    def frame(self):
        return pd.DataFrame(self.rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unique", type=Path, default=TREESPECIES / "data/processed/Metsaregister_2022_valid_unique.gpkg")
    ap.add_argument("--split", type=Path, default=TREESPECIES / "data/processed/Metsaregister_2022_valid_split.gpkg")
    ap.add_argument("--runs", nargs="+", type=Path, default=[Path(p) for p in (
        "aws_metsaregister_2022", "aws_metsaregister_2022_reused",
        "aws_fast_2025_v2", "aws_fast_2025_v3", "aws_fast_2025_v4")],
        help="Download output folders in merge order (each holds sentinel2_aws_fast.csv and groups/)")
    ap.add_argument("--merged-csv", type=Path, default=Path("data/intermediate/metsaregister_2022_sentinel2_split.csv"))
    ap.add_argument("--merged-parquet", type=Path, default=Path("data/intermediate/metsaregister_2022_sentinel2_split.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("analysis/metsaregister_2022"),
                    help="Summary and file inventory.")
    ap.add_argument("--stand-out", type=Path,
                    default=Path("outputs/metsaregister_2022/sentinel2_download_validation.csv"),
                    help="Per-stand table (large).")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stand_out.parent.mkdir(parents=True, exist_ok=True)
    S = Summary()
    run_names = [p.name for p in args.runs]
    primary = {0, 1}  # runs made for the 2022 set; v2-v4 are reused team runs

    # ---------------- GeoPackages ----------------
    print("Reading GeoPackages (attributes only)")
    uniq = pyogrio.read_dataframe(args.unique, columns=["id"], read_geometry=False)
    split = pyogrio.read_dataframe(args.split, columns=["id", "subregion", "dataset_split"], read_geometry=False)
    uid = to_int_id(uniq["id"].to_numpy())
    sid = to_int_id(split["id"].to_numpy())
    S.add("inputs", "unique_gpkg", "rows", len(uid))
    S.add("inputs", "unique_gpkg", "unique_ids", int(np.unique(uid).size))
    S.add("inputs", "unique_gpkg", "unparseable_ids", int((uid < 0).sum()),
          "failure" if (uid < 0).any() else "info")
    S.add("inputs", "unique_gpkg", "duplicate_ids", int(len(uid) - np.unique(uid).size),
          "failure" if len(uid) != np.unique(uid).size else "info")
    S.add("inputs", "split_gpkg", "rows", len(sid))
    S.add("inputs", "split_gpkg", "unique_ids", int(np.unique(sid).size))
    S.add("inputs", "split_gpkg", "ids_not_in_unique", int((~np.isin(sid, uid)).sum()),
          "failure" if (~np.isin(sid, uid)).any() else "info")

    # ---------------- 1/5/6: scan download CSVs ----------------
    scans = []
    inventory = []
    for code, run in enumerate(args.runs):
        path = run / "sentinel2_aws_fast.csv"
        print(f"Scanning {path}")
        r = scan_csv(path, run.name)
        r["code"] = code
        scans.append(r)
        missing_cols = [c for c in REQUIRED if c not in r["header"]]
        inventory.append(dict(file=str(path), size_bytes=path.stat().st_size, rows=r["rows"],
                              columns=len(r["header"]), date_min=r["date_min"], date_max=r["date_max"],
                              missing_required=";".join(missing_cols)))
        sec = f"file:{run.name}"
        S.add(sec, "inventory", "size_bytes", path.stat().st_size)
        S.add(sec, "inventory", "rows", r["rows"])
        S.add(sec, "inventory", "columns", len(r["header"]), detail=";".join(r["header"]))
        S.add(sec, "inventory", "date_from_min", r["date_min"])
        S.add(sec, "inventory", "date_to_max", r["date_max"])
        S.add(sec, "inventory", "unique_stands", int(np.unique(r["id"]).size))
        S.add(sec, "columns", "missing_required_columns", len(missing_cols),
              "failure" if missing_cols else "info", ";".join(missing_cols))
        S.add(sec, "columns", "all_value_columns_numeric", int(r["numeric_ok"]),
              "info" if r["numeric_ok"] else "failure")
        S.add(sec, "dates", "rows_with_unexpected_interval", int(r["bad_date"].sum()),
              "failure" if r["bad_date"].any() else "info",
              "date_from not a 2025 10-day window start or date_to not its end")
        S.add(sec, "ids", "unparseable_ids", int((r["id"] < 0).sum()),
              "failure" if (r["id"] < 0).any() else "info")
        for col, d in r["stats"].s.items():
            S.add(sec, f"values:{col}", "null", d["null"])
            S.add(sec, f"values:{col}", "nan", d["nan"], "warning" if d["nan"] else "info")
            S.add(sec, f"values:{col}", "inf", d["posinf"] + d["neginf"],
                  "failure" if d["posinf"] + d["neginf"] else "info")
            S.add(sec, f"values:{col}", "non_numeric", d["non_numeric"],
                  "failure" if d["non_numeric"] else "info")
            S.add(sec, f"values:{col}", "invalid_out_of_hard_range", d["hard_out"],
                  "failure" if d["hard_out"] else "info", "bounds: %s" % (HARD[col.rsplit('_', 1)[0]],))
            S.add(sec, f"values:{col}", "unusual_out_of_soft_range", d["soft_out"],
                  "warning" if d["soft_out"] else "info", "bounds: %s" % (SOFT[col.rsplit('_', 1)[0]],))
            S.add(sec, f"values:{col}", "min", d["min"] if np.isfinite(d["min"]) else None)
            S.add(sec, f"values:{col}", "max", d["max"] if np.isfinite(d["max"]) else None)
        S.add(sec, "rows", "rows_all_values_null(no_usable_pixels)", int(r["all_null"].sum()))
        S.add(sec, "rows", "rows_partially_null", int(r["partial_null"].sum()),
              "failure" if r["partial_null"].any() else "info")

    # ---------------- audits (valid pixels) ----------------
    print("Reading group audit JSONs")
    jobs = [(code, str(g)) for code, run in enumerate(args.runs)
            for g in sorted((run / "groups").iterdir()) if g.is_dir()]
    audit_parts = []
    group_done = {c: [0, 0, 0] for c in range(len(args.runs))}  # groups, done, done_rows
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(read_group_audits, jobs, chunksize=1)):
            code, gname, done, done_rows, ids, wins, cells, valid, cand = res
            group_done[code][0] += 1
            group_done[code][1] += int(done)
            group_done[code][2] += done_rows or 0
            audit_parts.append(pd.DataFrame(dict(run=np.int8(code), id=ids, win=wins, cells=cells,
                                                 valid=valid, cand=cand)))
            print(f"  groups {i + 1}/{len(jobs)}", end="\r", flush=True)
    print()
    audits = pd.concat(audit_parts, ignore_index=True)
    del audit_parts
    for code, run in enumerate(args.runs):
        sec = f"file:{run.name}"
        g, d, rows = group_done[code]
        S.add(sec, "groups", "groups", g)
        S.add(sec, "groups", "groups_without_done_json", g - d, "failure" if g != d else "info")
        S.add(sec, "groups", "done_json_rows_minus_csv_rows", rows - scans[code]["rows"],
              "failure" if rows != scans[code]["rows"] else "info")

    # ---------------- raw row table ----------------
    raw = pd.DataFrame({
        "run": np.concatenate([np.full(s["rows"], s["code"], np.int8) for s in scans]),
        "id": np.concatenate([s["id"] for s in scans]),
        "win": np.concatenate([s["win"] for s in scans]),
        "all_null": np.concatenate([s["all_null"] for s in scans]),
        "partial_null": np.concatenate([s["partial_null"] for s in scans]),
        "inf": np.concatenate([s["inf"] for s in scans]),
        "hard_out": np.concatenate([s["hard_out"] for s in scans]),
        "soft_out": np.concatenate([s["soft_out"] for s in scans]),
        "bad_date": np.concatenate([s["bad_date"] for s in scans]),
        "hash": np.concatenate([s["hash"] for s in scans]),
    })
    for s in scans:
        for k in list(s):
            if isinstance(s[k], np.ndarray):
                s[k] = None
    uid_set = np.unique(uid)

    # ---------------- 2: IDs exist in unique ----------------
    raw["in_unique"] = np.isin(raw["id"].to_numpy(), uid_set)
    for code, name in enumerate(run_names):
        sub = raw[raw["run"] == code]
        bad_ids = np.unique(sub.loc[~sub["in_unique"], "id"])
        sev = ("failure" if code in primary else "warning") if bad_ids.size else "info"
        S.add(f"file:{name}", "ids_in_unique_gpkg", "stands_not_in_unique", int(bad_ids.size), sev,
              "reused team run: extra stands are dropped by the merge" if code not in primary else "")
        S.add(f"file:{name}", "ids_in_unique_gpkg", "rows_not_in_unique", int((~sub["in_unique"]).sum()), sev)

    # ---------------- 8: duplicate queries ----------------
    key = raw["id"].to_numpy() * 64 + raw["win"].to_numpy().astype(np.int64)
    raw["key"] = key
    dup_within = raw.duplicated(["run", "key"], keep=False)
    for code, name in enumerate(run_names):
        m = dup_within & (raw["run"] == code)
        n_keys = raw.loc[m, ["key"]].drop_duplicates().shape[0]
        conflicts = raw.loc[m].groupby("key")["hash"].nunique()
        n_conf = int((conflicts > 1).sum())
        S.add(f"file:{name}", "duplicate_rows_within_file", "stand_intervals_with_more_than_one_row", n_keys,
              ("failure" if code in primary else "warning") if n_keys else "info")
        S.add(f"file:{name}", "duplicate_rows_within_file", "of_which_with_different_values", n_conf,
              "failure" if n_conf else "info")
    adup = audits.duplicated(["run", "id", "win"], keep=False)
    for code, name in enumerate(run_names):
        m = adup & (audits["run"] == code)
        n = int(audits.loc[m, ["id", "win"]].drop_duplicates().shape[0])
        S.add(f"file:{name}", "duplicate_queries_within_run", "stand_intervals_computed_more_than_once", n,
              ("failure" if code in primary else "warning") if n else "info",
              "from group audits (every stand-window computation is audited)")
    # cross-run: stands present in more than one file
    stand_runs = raw[["id", "run"]].drop_duplicates()
    nruns = stand_runs.groupby("id")["run"].nunique()
    multi = nruns[nruns > 1].index.to_numpy()
    S.add("cross_file", "stands_in_multiple_files", "stands", int(multi.size),
          "warning" if multi.size else "info", "merge keeps the first file in merge order")
    first = raw[raw["run"] == 0]["id"].unique()
    second = raw[raw["run"] == 1]["id"].unique()
    overlap01 = np.intersect1d(first, second)
    S.add("cross_file", "2022_main_vs_reused_overlap", "stands", int(overlap01.size),
          "failure" if overlap01.size else "info",
          "the 2022 main run and the reused re-download should be disjoint")
    for a in range(len(run_names)):
        for b in range(a + 1, len(run_names)):
            ia = raw.loc[raw["run"] == a, ["key", "hash"]].drop_duplicates("key")
            ib = raw.loc[raw["run"] == b, ["key", "hash"]].drop_duplicates("key")
            j = ia.merge(ib, on="key", suffixes=("_a", "_b"))
            if len(j):
                diff = int((j["hash_a"] != j["hash_b"]).sum())
                S.add("cross_file", f"{run_names[a]}__vs__{run_names[b]}", "shared_stand_intervals", len(j))
                S.add("cross_file", f"{run_names[a]}__vs__{run_names[b]}", "shared_with_different_values", diff,
                      "warning" if diff else "info")

    # ---------------- effective rows (merge semantics) ----------------
    eff_run = raw.groupby("id")["run"].min()
    raw["eff"] = raw["run"].to_numpy() == eff_run.reindex(raw["id"]).to_numpy()
    eff = raw[raw["eff"]].copy()

    # stand index: unique gpkg ids first, then extra ids
    extra = np.setdiff1d(eff_run.index.to_numpy(), uid_set)
    all_ids = np.concatenate([uid, extra])
    order = np.argsort(all_ids, kind="stable")
    sorted_ids = all_ids[order]

    def idx(ids):
        pos = np.searchsorted(sorted_ids, ids)
        return order[pos]

    n_st = all_ids.size
    eff["s"] = idx(eff["id"].to_numpy())
    present = np.zeros((n_st, N_WIN), bool)
    rowcount = np.zeros((n_st, N_WIN), np.int16)
    good = eff["win"].to_numpy() >= 0
    np.add.at(rowcount, (eff["s"].to_numpy()[good], eff["win"].to_numpy()[good]), 1)
    present = rowcount > 0
    nullrow = np.zeros((n_st, N_WIN), bool)
    m = good & eff["all_null"].to_numpy()
    nullrow[eff["s"].to_numpy()[m], eff["win"].to_numpy()[m]] = True

    def per_stand(col):
        return np.bincount(eff["s"].to_numpy(), weights=eff[col].to_numpy().astype(float), minlength=n_st).astype(np.int64)

    eff_rows = np.bincount(eff["s"].to_numpy(), minlength=n_st)
    stand_run = np.full(n_st, -1, np.int8)
    stand_run[idx(eff_run.index.to_numpy())] = eff_run.to_numpy()
    stand_nfiles = np.zeros(n_st, np.int8)
    stand_nfiles[idx(nruns.index.to_numpy())] = nruns.to_numpy()
    dup_rows_any = np.zeros(n_st, np.int64)
    if dup_within.any():
        d = raw.loc[dup_within].drop_duplicates(["run", "key"])
        np.add.at(dup_rows_any, idx(d["id"].to_numpy()), 1)
    raw_cols = ["run", "id", "key", "hash"]
    raw = raw[raw_cols]

    # audits for the effective run of each stand
    audits = audits[audits["id"].isin(eff_run.index) | audits["id"].isin(uid_set)]
    a_s = idx(audits["id"].to_numpy()) if len(audits) else np.array([], int)
    in_index = sorted_ids[np.searchsorted(sorted_ids, audits["id"].to_numpy()).clip(0, n_st - 1)] == audits["id"].to_numpy()
    audits = audits[in_index]
    a_s = idx(audits["id"].to_numpy())
    audits["s"] = a_s
    # use audits from the stand's effective run; stands without data use any run's audit
    target_run = np.where(stand_run >= 0, stand_run, -1)
    use = (audits["run"].to_numpy() == target_run[a_s]) | (target_run[a_s] == -1)
    au = audits[use].drop_duplicates(["s", "win"])
    audited = np.zeros((n_st, N_WIN), bool)
    cand = np.zeros((n_st, N_WIN), np.int16)
    valid = np.zeros((n_st, N_WIN), np.int32)
    cells = np.zeros(n_st, np.int32)
    audited[au["s"], au["win"]] = True
    cand[au["s"], au["win"]] = au["cand"]
    valid[au["s"], au["win"]] = au["valid"]
    np.maximum.at(cells, au["s"].to_numpy(), au["cells"].to_numpy())
    audit_runs_per_stand = audits.groupby("s")["run"].nunique()
    queried_runs = np.zeros(n_st, np.int8)
    queried_runs[audit_runs_per_stand.index.to_numpy()] = audit_runs_per_stand.to_numpy()
    del audits

    has_audit = audited.any(axis=1)
    # 4: interval completeness
    missing = ~present
    miss_no_scene = missing & audited & (cand == 0)
    miss_dropped = missing & audited & (cand > 0)
    miss_unexplained = missing & ~audited
    # 7: usable pixels
    zero_valid_row = present & nullrow
    zero_valid_audit_mismatch = present & audited & ((valid == 0) != nullrow)
    row_without_scene = present & audited & (cand == 0)
    usable = present & ~nullrow
    vfrac = np.where(audited & (cand > 0) & (cells[:, None] > 0), valid / np.maximum(cells[:, None], 1), np.nan)

    in_unique = np.zeros(n_st, bool)
    in_unique[: uid.size] = True
    split_map = split.assign(id=sid).drop_duplicates("id").set_index("id")
    sub_of = split_map["subregion"].reindex(all_ids).to_numpy(dtype=object)
    spl_of = split_map["dataset_split"].reindex(all_ids).to_numpy(dtype=object)
    in_split = pd.notna(sub_of)
    has_data = eff_rows > 0
    n_partial = per_stand("partial_null")
    n_inf = per_stand("inf")
    n_hard = per_stand("hard_out")
    n_soft = per_stand("soft_out")
    n_baddate = per_stand("bad_date")
    n_present = present.sum(1)
    dup_eff = (rowcount > 1).sum(1)

    def interval_list(mask):
        starts = np.array([s for s, _ in WINDOWS])
        out = np.empty(mask.shape[0], dtype=object)
        rows_any = mask.any(1)
        out[:] = ""
        for i in np.flatnonzero(rows_any):
            out[i] = ";".join(starts[mask[i]])
        return out

    print("Building stand table")
    stand = pd.DataFrame({
        "id": all_ids,
        "in_unique_gpkg": in_unique,
        "in_split_gpkg": in_split,
        "subregion": sub_of,
        "dataset_split": spl_of,
        "has_sentinel2": has_data,
        "source_file": np.where(stand_run >= 0, np.array(run_names + [""], dtype=object)[stand_run], ""),
        "n_files_with_stand": stand_nfiles,
        "n_runs_queried": queried_runs,
        "n_rows": eff_rows,
        "n_expected_intervals": N_WIN,
        "n_intervals_present": n_present,
        "n_intervals_missing": missing.sum(1),
        "n_missing_no_scene": miss_no_scene.sum(1),
        "n_missing_scene_but_no_row": miss_dropped.sum(1),
        "n_missing_no_audit": miss_unexplained.sum(1),
        "missing_intervals": interval_list(missing),
        "n_intervals_duplicate_rows": dup_eff,
        "n_intervals_duplicate_rows_any_file": dup_rows_any,
        "n_intervals_no_usable_pixels": zero_valid_row.sum(1),
        "no_usable_pixel_intervals": interval_list(zero_valid_row),
        "n_intervals_usable": usable.sum(1),
        "polygon_cells": cells,
        "valid_fraction_min": np.nanmin(np.where(np.isnan(vfrac), np.inf, vfrac), axis=1),
        "valid_fraction_mean": np.nanmean(np.where(np.isnan(vfrac).all(1, keepdims=True), 0, vfrac), axis=1),
        "n_audit_mask_mismatch": zero_valid_audit_mismatch.sum(1),
        "n_rows_partial_null": n_partial,
        "n_rows_inf": n_inf,
        "n_rows_hard_out_of_range": n_hard,
        "n_rows_soft_out_of_range": n_soft,
        "n_rows_bad_interval_dates": n_baddate,
        "has_audit": has_audit,
    })
    stand.loc[np.isinf(stand["valid_fraction_min"]), "valid_fraction_min"] = np.nan
    stand.loc[~(audited & (cand > 0)).any(1), "valid_fraction_mean"] = np.nan

    fails, warns = [], []
    def flag(lst, mask, text):
        lst.append(np.where(mask, text, ""))
    flag(fails, stand["in_split_gpkg"] & ~stand["has_sentinel2"], "missing_entirely")
    primary_names = np.array([run_names[c] for c in sorted(primary) if c < len(run_names)], dtype=object)
    from_primary = stand["source_file"].isin(primary_names)
    flag(fails, ~stand["in_unique_gpkg"] & from_primary, "id_not_in_unique_gpkg")
    flag(warns, ~stand["in_unique_gpkg"] & ~from_primary, "id_not_in_unique_gpkg_reused_run")
    flag(fails, stand["n_intervals_duplicate_rows"] > 0, "duplicate_rows_same_interval")
    flag(fails, stand["n_missing_scene_but_no_row"] > 0, "scene_available_but_row_missing")
    flag(fails, stand["n_audit_mask_mismatch"] > 0, "values_inconsistent_with_valid_pixel_audit")
    flag(fails, stand["n_rows_partial_null"] > 0, "partially_null_rows")
    flag(fails, stand["n_rows_inf"] > 0, "infinite_values")
    flag(fails, stand["n_rows_hard_out_of_range"] > 0, "impossible_values")
    flag(fails, stand["n_rows_bad_interval_dates"] > 0, "unexpected_interval_dates")
    flag(warns, stand["in_unique_gpkg"] & ~stand["in_split_gpkg"], "not_in_split_gpkg")
    flag(warns, ~stand["in_split_gpkg"] & stand["in_unique_gpkg"] & ~stand["has_sentinel2"], "missing_entirely_outside_split")
    flag(warns, stand["has_sentinel2"] & (stand["n_intervals_usable"] == 0), "no_usable_interval")
    flag(warns, (stand["n_missing_no_audit"] > 0) & stand["has_sentinel2"], "missing_interval_unexplained")
    flag(warns, stand["n_files_with_stand"] > 1, "stand_in_multiple_files")
    flag(warns, stand["n_intervals_duplicate_rows_any_file"] > 0, "duplicate_rows_in_non_source_file")
    flag(warns, stand["n_rows_soft_out_of_range"] > 0, "unusual_values")
    flag(warns, stand["has_sentinel2"] & ~stand["has_audit"], "no_valid_pixel_audit")

    def join(parts):
        arr = np.array(parts, dtype=object).T
        return [";".join(x for x in row if x) for row in arr]
    stand["failures"] = join(fails)
    stand["warnings"] = join(warns)
    stand["status"] = np.where(stand["failures"] != "", "failure",
                               np.where(stand["warnings"] != "", "warning", "ok"))

    # ---------------- 3/4/7 summaries ----------------
    U = stand[stand["in_unique_gpkg"]]
    S.add("coverage", "unique_gpkg_stands", "total", len(U))
    S.add("coverage", "unique_gpkg_stands", "with_sentinel2", int(U["has_sentinel2"].sum()))
    miss_all = U[~U["has_sentinel2"]]
    S.add("coverage", "unique_gpkg_stands", "missing_entirely", len(miss_all),
          "warning" if len(miss_all) else "info")
    S.add("coverage", "unique_gpkg_stands", "missing_entirely_and_in_split",
          int(miss_all["in_split_gpkg"].sum()), "failure" if miss_all["in_split_gpkg"].any() else "info")
    S.add("coverage", "unique_gpkg_stands", "missing_entirely_and_outside_split",
          int((~miss_all["in_split_gpkg"]).sum()), "warning" if (~miss_all["in_split_gpkg"]).any() else "info",
          "stands outside all subregions; also skipped by the merge")
    S.add("coverage", "unique_gpkg_stands", "with_duplicate_request_results_in_source_file",
          int((U["n_intervals_duplicate_rows"] > 0).sum()),
          "failure" if (U["n_intervals_duplicate_rows"] > 0).any() else "info")
    S.add("coverage", "unique_gpkg_stands", "with_duplicate_rows_in_any_file",
          int((U["n_intervals_duplicate_rows_any_file"] > 0).sum()),
          "warning" if (U["n_intervals_duplicate_rows_any_file"] > 0).any() else "info")
    S.add("coverage", "unique_gpkg_stands", "in_more_than_one_file", int((U["n_files_with_stand"] > 1).sum()),
          "warning" if (U["n_files_with_stand"] > 1).any() else "info")
    S.add("coverage", "unique_gpkg_stands", "queried_in_more_than_one_run", int((U["n_runs_queried"] > 1).sum()),
          "warning" if (U["n_runs_queried"] > 1).any() else "info",
          "intentional: 52,872 CDSE-era stands re-downloaded with AWS; v2-v4 overlaps")
    for name in run_names:
        S.add("coverage", "source_file_stands", name, int((U["source_file"] == name).sum()))
    S.add("coverage", "time_series_stands", "not_in_unique_gpkg", int((~stand["in_unique_gpkg"]).sum()),
          "warning" if (~stand["in_unique_gpkg"]).any() else "info",
          "all from reused team runs; not in the merged output")

    D = U[U["has_sentinel2"]]
    pm = present[: uid.size][U["has_sentinel2"].to_numpy()]
    S.add("intervals", "expected", "windows_per_stand", N_WIN, detail=f"{WINDOWS[0][0]}..{WINDOWS[-1][1]}, 10-day, half-open")
    S.add("intervals", "stands_with_data", "complete_all_windows", int((D["n_intervals_missing"] == 0).sum()))
    S.add("intervals", "stands_with_data", "with_missing_windows", int((D["n_intervals_missing"] > 0).sum()),
          "warning" if (D["n_intervals_missing"] > 0).any() else "info",
          "all explained by the scene filter unless missing_but_scene_available/missing_without_audit > 0")
    S.add("intervals", "stands_with_data", "missing_stand_windows_total", int(D["n_intervals_missing"].sum()))
    S.add("intervals", "stands_with_data", "missing_no_scene_in_window", int(D["n_missing_no_scene"].sum()),
          detail="no Sentinel-2 scene with eo:cloud_cover <= 30 intersected the stand in the window (downloader scene filter)")
    S.add("intervals", "stands_with_data", "missing_but_scene_available", int(D["n_missing_scene_but_no_row"].sum()),
          "failure" if D["n_missing_scene_but_no_row"].any() else "info")
    S.add("intervals", "stands_with_data", "missing_without_audit", int(D["n_missing_no_audit"].sum()),
          "warning" if D["n_missing_no_audit"].any() else "info")
    for q, v in D["n_intervals_present"].describe(percentiles=[.01, .05, .5, .95]).items():
        S.add("intervals", "windows_present_per_stand", q, float(v))
    for i, (s, e) in enumerate(WINDOWS):
        S.add("intervals", f"window:{s}", "stands_with_row", int(pm[:, i].sum()))
    S.add("valid_pixels", "rows", "rows_no_usable_pixels", int(D["n_intervals_no_usable_pixels"].sum()),
          "warning", "all statistics null: no SCL 4/5/6 pixel (cloud, shadow, snow, nodata)")
    S.add("valid_pixels", "rows", "rows_usable", int(D["n_intervals_usable"].sum()))
    S.add("valid_pixels", "stands", "stands_with_at_least_one_unusable_window",
          int((D["n_intervals_no_usable_pixels"] > 0).sum()))
    S.add("valid_pixels", "stands", "stands_with_no_usable_window", int((D["n_intervals_usable"] == 0).sum()),
          "warning" if (D["n_intervals_usable"] == 0).any() else "info")
    S.add("valid_pixels", "stands", "stands_with_valid_pixel_audit", int(D["has_audit"].sum()))
    S.add("valid_pixels", "stands", "stands_without_valid_pixel_audit", int((~D["has_audit"]).sum()),
          "warning" if (~D["has_audit"]).any() else "info")
    S.add("valid_pixels", "consistency", "rows_where_null_values_disagree_with_valid_pixels",
          int(D["n_audit_mask_mismatch"].sum()), "failure" if D["n_audit_mask_mismatch"].any() else "info")
    S.add("valid_pixels", "consistency", "rows_written_without_candidate_scene",
          int(row_without_scene[: uid.size].sum()), "failure" if row_without_scene.any() else "info")
    for q, v in D["n_intervals_usable"].describe(percentiles=[.01, .05, .5, .95]).items():
        S.add("valid_pixels", "usable_windows_per_stand", q, float(v))
    zv = zero_valid_row[: uid.size][U["has_sentinel2"].to_numpy()]
    for i, (s, e) in enumerate(WINDOWS):
        S.add("valid_pixels", f"window:{s}", "stands_no_usable_pixels", int(zv[:, i].sum()))
    for st in ("ok", "warning", "failure"):
        S.add("status", "stands", st, int((stand["status"] == st).sum()))
    for col, label in (("failures", "failure"), ("warnings", "warning")):
        counts = stand[col].str.split(";").explode()
        counts = counts[counts != ""].value_counts()
        for reason, n in counts.items():
            S.add("status", f"{label}_reason", reason, int(n), label)

    # ---------------- 9: join to split ----------------
    print("Checking split join and merged outputs")
    multi_sub = split.assign(id=sid).groupby("id")["subregion"].nunique()
    overlap_ids = multi_sub[multi_sub > 1].index.to_numpy()
    S.add("split_join", "split_gpkg", "stands_in_multiple_subregions", int(overlap_ids.size),
          "warning" if overlap_ids.size == 0 else "info",
          "split built with --assignment single: overlap stands get one subregion, so the multi-subregion "
          "case does not occur" if overlap_ids.size == 0 else "")
    j = split.assign(id=sid)[["id", "subregion", "dataset_split"]].merge(
        eff[["id", "win", "hash"]], on="id", how="left")
    S.add("split_join", "join", "split_rows", len(split))
    S.add("split_join", "join", "joined_rows", len(j))
    S.add("split_join", "join", "split_rows_without_statistics", int(j["win"].isna().groupby(j["id"]).all().sum()),
          "failure" if j["win"].isna().groupby(j["id"]).all().any() else "info")
    expected_join = int(eff_rows[idx(sid)].sum())
    S.add("split_join", "join", "joined_rows_expected(sum of stand rows per split row)", expected_join,
          "info" if expected_join == int(j["win"].notna().sum()) else "failure")
    if overlap_ids.size:
        o = j[j["id"].isin(overlap_ids)]
        per = o.groupby(["id", "win"])["hash"].nunique()
        S.add("split_join", "overlap", "overlap_stand_intervals_with_different_api_results", int((per > 1).sum()),
              "failure" if (per > 1).any() else "info")
        S.add("split_join", "overlap", "overlap_stands_with_duplicate_queries",
              int((stand.set_index("id").loc[overlap_ids, "n_intervals_duplicate_rows"] > 0).sum()))
    del j

    # merged output (Parquet = same content as merged CSV)
    if args.merged_parquet.exists():
        pf = pq.ParquetFile(args.merged_parquet)
        cols = pf.schema_arrow.names
        sec = "file:merged_parquet"
        S.add(sec, "inventory", "size_bytes", args.merged_parquet.stat().st_size)
        S.add(sec, "inventory", "rows", pf.metadata.num_rows)
        S.add(sec, "inventory", "columns", len(cols), detail=";".join(cols))
        missing_cols = [c for c in REQUIRED + ["subregion", "split"] if c not in cols]
        S.add(sec, "columns", "missing_required_columns", len(missing_cols),
              "failure" if missing_cols else "info", ";".join(missing_cols))
        numeric = all(pa.types.is_floating(pf.schema_arrow.field(c).type) or pa.types.is_integer(pf.schema_arrow.field(c).type)
                      for c in VALUE_COLS if c in cols)
        S.add(sec, "columns", "all_value_columns_numeric", int(numeric), "info" if numeric else "failure")
        stats = ColumnStats()
        mres = scan_table_batches(pf.iter_batches(batch_size=500_000,
                                                  columns=["id", "date_from", "date_to"] + VALUE_COLS + ["subregion", "split"]),
                                  "merged parquet", stats, labels=True)
        S.add(sec, "inventory", "date_from_min", mres["date_min"])
        S.add(sec, "inventory", "date_to_max", mres["date_max"])
        for col, d in stats.s.items():
            S.add(sec, f"values:{col}", "null", d["null"])
            S.add(sec, f"values:{col}", "nan", d["nan"], "warning" if d["nan"] else "info")
            S.add(sec, f"values:{col}", "inf", d["posinf"] + d["neginf"], "failure" if d["posinf"] + d["neginf"] else "info")
            S.add(sec, f"values:{col}", "invalid_out_of_hard_range", d["hard_out"], "failure" if d["hard_out"] else "info")
            S.add(sec, f"values:{col}", "unusual_out_of_soft_range", d["soft_out"], "warning" if d["soft_out"] else "info")
        mk = mres["id"] * 64 + mres["win"].astype(np.int64)
        mdf = pd.DataFrame({"key": mk, "id": mres["id"], "hash": mres["hash"],
                            "subregion": mres["subregion"], "split": mres["split"]})
        S.add(sec, "duplicates", "duplicate_stand_intervals", int(mdf["key"].duplicated().sum()),
              "failure" if mdf["key"].duplicated().any() else "info")
        S.add(sec, "ids", "stands", int(mdf["id"].nunique()))
        S.add(sec, "ids", "stands_not_in_split_gpkg", int((~np.isin(mdf["id"].unique(), sid)).sum()),
              "failure" if (~np.isin(mdf["id"].unique(), sid)).any() else "info")
        S.add(sec, "ids", "split_stands_without_rows", int((~np.isin(sid, mdf["id"].unique())).sum()),
              "failure" if (~np.isin(sid, mdf["id"].unique())).any() else "info")
        exp = eff[np.isin(eff["id"].to_numpy(), sid)][["key", "hash"]]
        cmp = exp.merge(mdf[["key", "hash"]], on="key", how="outer", suffixes=("_src", "_merged"), indicator=True)
        S.add(sec, "vs_source", "rows_only_in_source", int((cmp["_merge"] == "left_only").sum()),
              "failure" if (cmp["_merge"] == "left_only").any() else "info")
        S.add(sec, "vs_source", "rows_only_in_merged", int((cmp["_merge"] == "right_only").sum()),
              "failure" if (cmp["_merge"] == "right_only").any() else "info")
        both = cmp[cmp["_merge"] == "both"]
        hash_diff = both.loc[both["hash_src"] != both["hash_merged"], "key"].to_numpy()
        S.add(sec, "vs_source", "rows_with_different_float32_hash", int(hash_diff.size), "info",
              "candidates for the tolerance comparison below")
        n_diff, max_rel = 0, 0.0
        if hash_diff.size:
            print(f"Tolerance check of {hash_diff.size:,} rows")
            keyset = pd.Index(np.unique(hash_diff))
            eff_keys = eff.loc[eff["key"].isin(keyset), ["key", "run"]]
            src_parts = []
            for code, run in enumerate(args.runs):
                ks = pd.Index(eff_keys.loc[eff_keys["run"] == code, "key"])
                if len(ks):
                    path = run / "sentinel2_aws_fast.csv"
                    header = path.open(encoding="utf-8").readline().strip().split(",")
                    src_parts.append(collect_values(csv_batches(path, header, True), ks))
            src_v = pd.concat(src_parts).set_index("key").sort_index()
            mrg_v = collect_values(pf.iter_batches(batch_size=500_000,
                                                   columns=["id", "date_from"] + VALUE_COLS), keyset)
            mrg_v = mrg_v.set_index("key").reindex(src_v.index)
            A, B = src_v[VALUE_COLS].to_numpy(), mrg_v[VALUE_COLS].to_numpy()
            null_diff = (np.isnan(A) != np.isnan(B)).any(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = np.abs(A - B) / np.maximum(np.abs(B), 1e-12)
            rel[np.isnan(rel)] = 0
            n_diff = int((null_diff | (rel > 1e-9).any(1)).sum())
            max_rel = float(rel.max()) if rel.size else 0.0
        S.add(sec, "vs_source", "rows_with_different_values(rel_tol_1e-9)", n_diff,
              "failure" if n_diff else "info",
              f"max relative difference {max_rel:.3g} (CSV float parsing round-trip)")
        lab = split_map.reindex(mdf["id"].to_numpy())
        wrong = (lab["subregion"].to_numpy(dtype=object) != mdf["subregion"].to_numpy()) | \
                (lab["dataset_split"].to_numpy(dtype=object) != mdf["split"].to_numpy())
        S.add(sec, "split_labels", "rows_with_subregion_or_split_not_matching_gpkg", int(wrong.sum()),
              "failure" if wrong.any() else "info")
        inventory.append(dict(file=str(args.merged_parquet), size_bytes=args.merged_parquet.stat().st_size,
                              rows=pf.metadata.num_rows, columns=len(cols), date_min=mres["date_min"],
                              date_max=mres["date_max"], missing_required=";".join(missing_cols)))
    if args.merged_csv.exists():
        sec = "file:merged_csv"
        header = args.merged_csv.open(encoding="utf-8").readline().strip().split(",")
        lines = 0
        with args.merged_csv.open("rb") as f:
            for block in iter(lambda: f.read(64 << 20), b""):
                lines += block.count(b"\n")
        S.add(sec, "inventory", "size_bytes", args.merged_csv.stat().st_size)
        S.add(sec, "inventory", "rows", lines - 1, detail="line count minus header")
        S.add(sec, "inventory", "columns", len(header), detail=";".join(header))
        if args.merged_parquet.exists():
            S.add(sec, "inventory", "rows_minus_parquet_rows", lines - 1 - pf.metadata.num_rows,
                  "failure" if lines - 1 != pf.metadata.num_rows else "info")
        inventory.append(dict(file=str(args.merged_csv), size_bytes=args.merged_csv.stat().st_size,
                              rows=lines - 1, columns=len(header), date_min="(see parquet)", date_max="(see parquet)",
                              missing_required=";".join(c for c in REQUIRED if c not in header)))

    # ---------------- write ----------------
    stand_path = args.stand_out
    summary_path = args.out_dir / "sentinel2_download_validation_summary.csv"
    for frame, path in ((stand, stand_path), (S.frame(), summary_path)):
        tmp = path.with_suffix(".tmp.csv")
        frame.to_csv(tmp, index=False)
        os.replace(tmp, path)
    pd.DataFrame(inventory).to_csv(args.out_dir / "sentinel2_download_validation_files.csv", index=False)
    sm = S.frame()
    print(f"\nWrote {stand_path} ({len(stand):,} stands) and {summary_path} ({len(sm)} rows)")
    print("\nFAILURES (value > 0):")
    f = sm[(sm["severity"] == "failure") & (pd.to_numeric(sm["value"], errors="coerce") > 0)]
    print(f.to_string(index=False) if len(f) else "  none")
    print("\nWARNINGS (value > 0):")
    w = sm[(sm["severity"] == "warning") & (pd.to_numeric(sm["value"], errors="coerce") > 0)]
    print(w.to_string(index=False) if len(w) else "  none")


if __name__ == "__main__":
    sys.exit(main())
