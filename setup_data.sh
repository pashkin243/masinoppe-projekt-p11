#!/usr/bin/env bash
# setup_data.sh - builds the TreeSpecies data/ layout from raw_inputs.zip.
#
# Put this script and raw_inputs.zip in the project root (e.g. ~/Desktop/TreeSpecies):
#     bash setup_data.sh
#
# - Extracts the zip into a temporary folder (the zip itself is never modified).
# - Moves each file to the place the code expects (data/raw, data/intermediate, ...).
# - Never overwrites: files that already exist are skipped, so it is safe to re-run.
# - Creates every directory listed in configs/paths.yaml, plus the output folders.
# - Ends with a check report of what is in place and what is not in the zip.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT" || exit 1

ZIP="raw_inputs.zip"
RAW="data/raw"
INTER="data/intermediate"
DAILY="$INTER/EXP047_composition_daily"
PROC="data/processed"
REF="data/reference/clearcut_overlap"
EXT="data/external"
AUX_ANALYSIS="analysis/EXP027_subregion2_daily_stats/tables"
AUX_EXP="experiments/EXP027_subregion2_daily_stats/tables"

n_placed=0; n_skipped=0; n_missing=0

if [ ! -f "$ZIP" ]; then
  echo "ERROR: $ZIP not found in $ROOT. Put the zip next to this script and run again." >&2
  exit 1
fi

# ---------- 1. extract to a temp folder (inside the project: same filesystem, fast mv) ----------
TMP="$(mktemp -d "$ROOT/.raw_inputs_extract.XXXXXX")" || exit 1
trap 'rm -rf "$TMP"' EXIT

echo "Extracting $ZIP ..."
if command -v unzip >/dev/null 2>&1; then
  unzip -q "$ZIP" -d "$TMP" || { echo "ERROR: unzip failed." >&2; exit 1; }
elif command -v python3 >/dev/null 2>&1; then
  python3 -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$ZIP" "$TMP" \
    || { echo "ERROR: extraction failed." >&2; exit 1; }
else
  echo "ERROR: need either 'unzip' or 'python3' to extract the zip." >&2
  exit 1
fi

# The zip may or may not have a top-level folder: find the one holding 1_forest_register.
marker="$(find "$TMP" -type d -name 1_forest_register -not -path '*/__MACOSX/*' -print -quit)"
if [ -z "$marker" ]; then
  echo "ERROR: 1_forest_register/ not found inside $ZIP - is this the right zip?" >&2
  exit 1
fi
SRC="$(dirname "$marker")"

# ---------- helpers ----------
# place SRC DST [cp]   (default: move; skips if DST exists or SRC is missing)
place() {
  local src="$1" dst="$2" mode="${3:-mv}"
  if [ ! -e "$src" ]; then
    echo "  missing in zip: ${src#"$SRC"/}"; n_missing=$((n_missing+1)); return
  fi
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    echo "  skip (exists):  $dst"; n_skipped=$((n_skipped+1)); return
  fi
  mkdir -p "$(dirname "$dst")"
  if [ "$mode" = cp ]; then cp -p "$src" "$dst"; else mv "$src" "$dst"; fi
  echo "  placed:         $dst"; n_placed=$((n_placed+1))
}

# place_glob SRC_DIR PATTERN DEST_DIR   (every match keeps its own file name)
place_glob() {
  local f found=0
  for f in "$1"/$2; do
    [ -e "$f" ] || continue
    found=1
    place "$f" "$3/$(basename "$f")"
  done
  if [ "$found" = 0 ]; then
    echo "  missing in zip: ${1#"$SRC"/}/$2"; n_missing=$((n_missing+1))
  fi
}

# ---------- 2. folders ----------
echo
echo "Creating folders ..."
make_dirs_from_paths_yaml() {
  local yaml="configs/paths.yaml" d
  if [ ! -f "$yaml" ]; then
    echo "  note: $yaml not found - using the fixed folder list only"; return
  fi
  # Takes the value of every simple 'key: value' line that looks like a relative directory.
  while IFS= read -r d; do
    [ -n "$d" ] && mkdir -p "$d" && echo "  dir (paths.yaml): $d"
  done < <(sed -E 's/#.*$//' "$yaml" \
           | sed -nE 's/^[[:space:]]*[A-Za-z0-9_]+:[[:space:]]*"?([^"[:space:]]+)"?[[:space:]]*$/\1/p' \
           | grep -E '^[A-Za-z_./][A-Za-z0-9_./-]*$' \
           | grep -vE '(^/|\.\.|\.[A-Za-z0-9]{1,5}$|^[0-9.]+$|^(true|false|null)$)')
}
make_dirs_from_paths_yaml

# Folders the scripts write to / read from (seen in the runs), in case paths.yaml misses any.
for d in "$RAW" "$INTER" "$DAILY" "$PROC" "$REF" "$EXT" \
         models/trained outputs/tables outputs/figures outputs/predictions \
         "$AUX_ANALYSIS" "$AUX_EXP"; do
  mkdir -p "$d"
done

# ---------- 3. place the files ----------
echo
echo "Placing files ..."

# data/raw - forest register stands
place_glob "$SRC/1_forest_register" "puuliik_filt_pindala2.*" "$RAW/puuliik_filt_pindala"
place_glob "$SRC/1_forest_register" "puuliik_pindala_SR2.*"   "$RAW"

# data/raw - sub-regions
place_glob "$SRC/2_subregions" "Subregion*" "$RAW/Subregions"

# data/raw - height raster, renamed to what the code expects (plus its .aux.xml)
place "$SRC/3_height/H_20_21_22_23_Subregion2.tif"         "$RAW/H_20_21_22_23.tif"
place "$SRC/3_height/H_20_21_22_23_Subregion2.tif.aux.xml" "$RAW/H_20_21_22_23.tif.aux.xml"

# data/raw - composition base dataset
place "$SRC/6_composition_daily/composition_base_2026_subregion2.gpkg" "$RAW/composition_base_2026_subregion2.gpkg"

# data/processed - canonical split
place "$SRC/5_split/final_split_clean.gpkg" "$PROC/final_split_clean.gpkg"

# data/intermediate - Sentinel-2 series
place_glob "$SRC/4_feature_tables"   "Subregion2_*_sentinel2_10day_timeseries.csv"        "$INTER"
place_glob "$SRC/6_composition_daily" "composition_*_sentinel2_daily_timeseries.csv"       "$DAILY"

# data/reference - clearcut filter result
place "$SRC/4_feature_tables/stands_overlapping_clearcuts_over20pct.csv" "$REF/stands_overlapping_clearcuts_over20pct.csv"

# height/soil table: README path (experiments/...) and the path the ablation scripts use (analysis/...)
place "$SRC/4_feature_tables/subregion2_parcel_height_soil.csv" "$AUX_EXP/subregion2_parcel_height_soil.csv" cp
place "$SRC/4_feature_tables/subregion2_parcel_height_soil.csv" "$AUX_ANALYSIS/subregion2_parcel_height_soil.csv"

# the zip's own notes
place "$SRC/README_raw_inputs.txt" "$EXT/README_raw_inputs.txt"

# ---------- 4. check report ----------
echo
echo "============================================================"
echo " CHECK REPORT"
echo "============================================================"
n_ok=0; n_bad=0
chk() {
  if [ -e "$1" ]; then n_ok=$((n_ok+1)); else echo "  [MISSING] $1"; n_bad=$((n_bad+1)); fi
}
chk "$RAW/puuliik_filt_pindala/puuliik_filt_pindala2.shp"
chk "$RAW/puuliik_pindala_SR2.shp"
for i in 1 2 3 4 5 6 7 8; do chk "$RAW/Subregions/Subregion$i.shp"; done
chk "$RAW/H_20_21_22_23.tif"
chk "$RAW/composition_base_2026_subregion2.gpkg"
chk "$PROC/final_split_clean.gpkg"
for s in train val test; do
  chk "$INTER/Subregion2_${s}_sentinel2_10day_timeseries.csv"
  chk "$DAILY/composition_${s}_sentinel2_daily_timeseries.csv"
done
chk "$REF/stands_overlapping_clearcuts_over20pct.csv"
chk "$AUX_EXP/subregion2_parcel_height_soil.csv"
chk "$AUX_ANALYSIS/subregion2_parcel_height_soil.csv"

echo "  Inputs in place: $n_ok   missing: $n_bad"
echo "  This run - placed: $n_placed   skipped (already there): $n_skipped   not in zip: $n_missing"
echo
echo "Not in the zip (only needed to REBUILD the data, not to reproduce the model results):"
echo "  data/raw/soil_siffer_10m.tif            (soil raster; step 6 + pixel map)"
echo "  data/raw/metsamask.tif                  (forest mask; pixel map)"
echo "  data/raw/SubR2_pl.shp                   (pixel-map validation)"
echo "  data/raw/tcd_2023/                      (tree cover density feature, EXP027 step 10)"
echo "  data/raw/data-1785007358127/*.csv       (composition table, build_composition_base_dataset.py)"
echo "  data/external/EestiLRjaan2025_kuni_veebr2026/   (clearcut polygons, clearcut_overlap.py)"
echo "  Sentinel-2 downloads (need CDSE credentials in .env)"
echo
if [ "$n_bad" -eq 0 ]; then
  echo "All expected inputs are in place."
else
  echo "Some expected inputs are missing - see the [MISSING] lines above."
  exit 1
fi
