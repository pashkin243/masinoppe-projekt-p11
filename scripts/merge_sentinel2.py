"""Merge stand statistics using disk-backed storage; Python standard library only."""
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
INDICES = ['NDVI', 'NDRE', 'NDMI', 'NBR', 'EVI', 'CIRE']
FEATURES = [f'{b}_{s}' for b in BANDS + INDICES for s in ('mean', 'median')]
COLUMNS = ['id', 'date_from', 'date_to'] + FEATURES + ['target', 'split', 'subregion']

def number(value, missing=False):
    value = value.strip()
    if missing and value.lower() in ('', 'nan', 'na', 'null', 'none'):
        return ''
    try:
        n = Decimal(value)
    except InvalidOperation:
        raise ValueError(f'Invalid number: {value!r}') from None
    if not n.is_finite():
        raise ValueError(f'Non-finite number: {value!r}')
    return format(n, 'f').rstrip('0').rstrip('.') if '.' in format(n, 'f') else format(n, 'f')

def date(value):
    d = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
    if d.tzinfo is None:
        raise ValueError('Dates must include a timezone')
    return d.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')

def normalize(row):
    row = dict(row)
    row['id'] = number(row['id'])
    if Decimal(row['id']) != Decimal(row['id']).to_integral_value():
        raise ValueError('Stand ID must be an integer')
    row['date_from'], row['date_to'] = date(row['date_from']), date(row['date_to'])
    if row['date_from'] >= row['date_to']:
        raise ValueError('Interval start must precede end')
    for f in FEATURES:
        row[f] = number(row[f], missing=True)
    for f in ('target', 'split', 'subregion'):
        row[f] = row[f].strip()
        if not row[f]:
            raise ValueError(f'Missing {f}')
    if row['split'] not in ('train', 'val', 'test'):
        raise ValueError('Unknown split')
    return [row[c] for c in COLUMNS]

def merge(input_dir, output_dir):
    files = sorted(p for p in input_dir.rglob('*.csv')
                   if 'coverage' not in p.name.lower())
    if not files:
        raise ValueError('No measurement CSVs found')
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise ValueError('Output directory must be outside the input directory')
    if output_dir.exists():
        raise ValueError('Output directory already exists; choose a new directory')
    output_dir.mkdir(parents=True)
    report = {'status': 'running', 'files': [], 'input_rows': 0, 'identical_duplicates_removed': 0,
              'empty_duplicates_replaced': 0, 'conflicting_keys': 0, 'merged_rows': 0}
    try:
        with tempfile.TemporaryDirectory(prefix='sentinel-merge-') as temp:
            db = sqlite3.connect(str(Path(temp) / 'rows.sqlite'))
            try:
                db.execute('CREATE TABLE variants (id TEXT, start TEXT, end TEXT, payload TEXT, source TEXT, line INTEGER, UNIQUE(id,start,end,payload))')
                db.execute('CREATE TABLE labels (id TEXT PRIMARY KEY, metadata TEXT)')
                for path in files:
                    print(f'Reading {path}', flush=True)
                    digest = hashlib.sha256()
                    with path.open('rb') as raw:
                        for chunk in iter(lambda: raw.read(1024*1024), b''):
                            digest.update(chunk)
                    count = 0
                    before = path.stat()
                    with path.open(encoding='utf-8-sig', newline='') as stream:
                        reader = csv.DictReader(stream)
                        if reader.fieldnames is None or len(reader.fieldnames) != len(COLUMNS) or set(reader.fieldnames) != set(COLUMNS):
                            raise ValueError(f'{path}: unexpected columns; input folder must contain only measurement and coverage CSVs')
                        for line, row in enumerate(reader, 2):
                            try:
                                if None in row or any(v is None for v in row.values()):
                                    raise ValueError('Incorrect column count')
                                values = normalize(row)
                                metadata = json.dumps(values[-3:])
                                old = db.execute('SELECT metadata FROM labels WHERE id=?', (values[0],)).fetchone()
                                if old and old[0] != metadata:
                                    raise ValueError('Stand has inconsistent target, split, or subregion')
                                db.execute('INSERT OR IGNORE INTO labels VALUES (?,?)', (values[0], metadata))
                                inserted = db.execute('INSERT OR IGNORE INTO variants VALUES (?,?,?,?,?,?)',
                                    (*values[:3], json.dumps(values), str(path.relative_to(input_dir)), line)).rowcount
                                report['identical_duplicates_removed'] += 1 - inserted
                            except ValueError as e:
                                raise ValueError(f'{path}:{line}: {e}') from e
                            count += 1
                            if count % 10000 == 0:
                                db.commit()
                    after = path.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise ValueError(f'{path} changed while being read; stop downloads before merging')
                    db.commit()
                    report['files'].append({'file': str(path.relative_to(input_dir)), 'rows': count, 'sha256': digest.hexdigest()})
                    report['input_rows'] += count
                report['unique_stands'] = db.execute('SELECT COUNT(*) FROM labels').fetchone()[0]
                pending = output_dir / 'combined.pending.csv'
                with pending.open('w', newline='', encoding='utf-8') as out, (output_dir/'conflicts.csv').open('w',newline='',encoding='utf-8') as conflict:
                    writer, cw = csv.writer(out), csv.writer(conflict)
                    writer.writerow(COLUMNS); cw.writerow(COLUMNS + ['source_file', 'source_line'])
                    cursor = db.execute('SELECT id,start,end,payload,source,line FROM variants ORDER BY id,start,end,payload')
                    import itertools
                    for key, group in itertools.groupby(cursor, key=lambda r: r[:3]):
                        variants = list(group)
                        populated = [r for r in variants if any(json.loads(r[3])[3:35])]
                        candidates = populated or variants
                        if len(candidates) > 1:
                            report['conflicting_keys'] += 1
                            for r in variants:
                                cw.writerow(json.loads(r[3]) + [r[4], r[5]])
                        else:
                            writer.writerow(json.loads(candidates[0][3]))
                            report['merged_rows'] += 1
                            report['empty_duplicates_replaced'] += len(variants) - 1
                if report['conflicting_keys']:
                    pending.unlink()
                    report['status'] = 'conflicts_require_resolution'
                    report['merged_rows'] = 0
                else:
                    pending.rename(output_dir/'sentinel2_combined.csv')
                    report['status'] = 'complete'
            finally:
                db.close()
    except Exception as e:
        report['status'] = 'failed'
        report['error'] = str(e)
        raise
    finally:
        (output_dir/'merge_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'complete' else 2

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    try:
        return merge(args.input_dir.resolve(), args.output_dir.resolve())
    except (ValueError, OSError, csv.Error) as e:
        print(f'ERROR: {e}')
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
