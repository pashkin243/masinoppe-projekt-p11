"""Convert a large Sentinel-2 statistics CSV to a compressed Parquet file for sharing.

Streams the CSV, so memory use stays small. ``id``, dates and the text columns
are stored as strings, every other column as float64 (values unchanged).
Output is written to ``*.tmp.parquet`` and renamed when complete.

Example:
python scripts/csv_to_parquet.py data/intermediate/metsaregister_2022_sentinel2_split.csv
"""

import argparse
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

TEXT_COLUMNS = {"id", "date_from", "date_to", "target", "split", "subregion", "dataset_split"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, help="Default: same name with .parquet")
    parser.add_argument("--compression-level", type=int, default=9, help="zstd level")
    args = parser.parse_args()
    output = args.output or args.csv.with_suffix(".parquet")
    if output.exists():
        raise FileExistsError(f"{output} exists; choose another --output")

    with args.csv.open("r", encoding="utf-8-sig") as stream:
        header = stream.readline().strip().split(",")
    column_types = {name: (pa.string() if name in TEXT_COLUMNS else pa.float64()) for name in header}
    reader = pacsv.open_csv(
        args.csv,
        read_options=pacsv.ReadOptions(block_size=64 << 20, encoding="utf-8", column_names=header, skip_rows=1),
        convert_options=pacsv.ConvertOptions(column_types=column_types, strings_can_be_null=True),
    )
    temporary = output.with_name(output.stem + ".tmp" + output.suffix)
    temporary.unlink(missing_ok=True)
    rows = 0
    with pq.ParquetWriter(temporary, reader.schema, compression="zstd",
                          compression_level=args.compression_level) as writer:
        for batch in reader:
            writer.write_batch(batch)
            rows += batch.num_rows
            print(f"  {rows:,} rows", end="\r", flush=True)
    if pq.ParquetFile(temporary).metadata.num_rows != rows:
        raise RuntimeError("Row count check failed")
    os.replace(temporary, output)
    print(f"\n{rows:,} rows: {args.csv.stat().st_size / 1e9:.2f} GB CSV -> "
          f"{output.stat().st_size / 1e9:.2f} GB {output}")
    print("Read with: pandas.read_parquet(path)  or  pyarrow.parquet.read_table(path)")


if __name__ == "__main__":
    main()
