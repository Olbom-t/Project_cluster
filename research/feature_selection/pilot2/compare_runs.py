"""Compare outputs of two independently executed runs, ignoring runtime and row order."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path


def canonical(path):
    if path.suffix == '.json':
        content = json.loads(path.read_text())
        content.pop('seconds', None)
        return json.dumps(content, sort_keys=True).encode()
    reader = gzip.open if path.suffix == '.gz' else open
    with reader(path, 'rt', encoding='utf-8-sig', newline='') as source:
        table = csv.reader(source)
        header = next(table)
        ordered = sorted(table)
    buf = io.StringIO(newline='')
    out = csv.writer(buf)
    out.writerow(header)
    out.writerows(ordered)
    return buf.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repeat', type=Path, help='results directory of the second run')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / 'results'
    checks = {}
    for folder in ('altai', 'rostov', ''):
        primary = sorted(p.name for p in (root / folder).iterdir()
                         if p.is_file() and p.name != 'reproducibility.json')
        secondary = sorted(p.name for p in (args.repeat / folder).iterdir()
                           if p.is_file() and p.name != 'reproducibility.json')
        assert primary == secondary, (folder, set(primary) ^ set(secondary))
        for name in primary:
            a = canonical(root / folder / name)
            b = canonical(args.repeat / folder / name)
            assert a == b, (folder, name)
            checks[str(Path(folder) / name)] = hashlib.sha256(a).hexdigest()
    receipt = dict(comparison='All cells, canonical CSV row order and decompressed content. '
                   'Elapsed seconds excluded from JSON. Row identifiers, pair counts, floating '
                   'values and assignment columns retained.', python=platform.python_version(),
                   packages={p:version(p) for p in ['numpy','scipy','pandas','scikit-learn','matplotlib','XlsxWriter']},
                   matched_files=len(checks), canonical_sha256=checks)
    (root / 'reproducibility.json').write_text(json.dumps(receipt, indent=2))
    print(f'{len(checks)} matching result files')


if __name__ == '__main__':
    main()
