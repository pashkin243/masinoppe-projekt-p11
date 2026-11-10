## Input data

Create a folder called `merge_inputs` in the repository. Put the measurements CSVs inside it. Use separate subfolders if the files have the same name:

```text
merge_inputs/
  teammate_1/sentinel2_10day_timeseries.csv
  teammate_2/sentinel2_10day_timeseries.csv
  teammate_3/sentinel2_10day_timeseries.csv
```

## Run the merge

Open a terminal in the repository folder and run:

```bash
python scripts/merge_sentinel2.py --input-dir merge_inputs --output-dir merge_outputs
```

The script reads all CSVs in the input folder and its subfolders. It leaves the original files unchanged.

## Check the output

Look in `merge_outputs`:

- `sentinel2_combined.csv` — the merged data, created only on success.
- `merge_report.json` — row counts, duplicates removed, and the result of the merge.
- `conflicts.csv` — different measurements found for the same stand and time interval; empty apart from its header when there are no conflicts.

Identical duplicates are removed using stand ID and interval dates. If one duplicate has only missing measurements and another has values, the populated row is kept.

If measurements conflict, no combined CSV is created. Check `conflicts.csv`.

For another run, choose a new output folder, such as `--output-dir merge_outputs_02`.