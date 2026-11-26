"""Validate the first receipt and package its linked historical research snapshot."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT.parent / 'validation_12'
sys.path.insert(0, str(PROTOCOL))
from verify_freeze import check


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def pack(core, output):
    check(core, PROTOCOL)
    with ZipFile(core) as snapshot:
        for name in snapshot.namelist():
            if name.endswith(('.py','.json','.md','.txt')):
                assert checksum(ROOT.parents[3]/name) == hashlib.sha256(snapshot.read(name)).hexdigest(), name
    registry=rows(ROOT/'registry.csv')
    assert [int(x['id']) for x in registry]==list(range(13,21))
    assert len({x['sha256'] for x in registry})==8
    assert [x['sha256'] for x in registry]==sorted(x['sha256'] for x in registry)
    for entry in registry:
        assert checksum(ROOT/'original'/entry['file'])==entry['sha256']
    assert checksum(ROOT/'normalized/14.csv')==registry[1]['normalized_sha256']
    labels=rows(ROOT/'tables/labels_14.csv')
    assert len({(x['uik'],x['source_line']) for x in labels})==len(labels)==1962
    assert len({x['label'] for x in labels})==50
    replays=rows(ROOT/'tables/replays.csv')
    assert len(replays)==len({x['seed'] for x in replays})==64
    expected={f'14_{model}_{j:02d}' for model in ['hyper','multi'] for j in range(32)}
    assert set((ROOT/'completed.log').read_text().splitlines())==expected
    for folder in ['A','B_choices','outer','B_groups','B_peers','timing']:
        assert {f.stem for f in (ROOT/'runs'/folder).glob('14_*')}==expected
    w=load_workbook(ROOT/'EV1.xlsx',read_only=True)
    for sheet,n in [('Сводка 20',20),('Приём 8',8),('Метки УИК',1962),('Группы',50),('Повторы',64)]:
        assert w[sheet].max_row==n+1
    w.close()
    results=sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                   and p.name!='SHA256SUMS')
    (ROOT/'SHA256SUMS').write_text(''.join(f'{checksum(p)}  {p.relative_to(ROOT)}\n' for p in results))
    prefix=Path('Project_cluster/research/feature_selection')
    with ZipFile(output,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for p in [*results, ROOT/'SHA256SUMS']:
            z.write(p,(prefix/ROOT.name/p.relative_to(ROOT)).as_posix())
        for p in sorted(PROTOCOL.iterdir()):
            if p.is_file():
                z.write(p,(prefix/PROTOCOL.name/p.name).as_posix())
        z.write(core,core.name)
        z.writestr('README.txt',
            'Сводка и отчёт — Project_cluster/research/feature_selection/EV1_results/EV1.xlsx и REPORT.md.\n'
            'Акт приёма восьми оригиналов — INTAKE.md в том же каталоге.\n'
            'Для воспроизведения распакуйте сначала этот ZIP, затем вложенный Project_cluster_structure_12.zip '
            'в тот же корень, сохранив дерево Project_cluster. Далее следуйте REPORT.md.\n'
            'Контрольные суммы результатов — EV1_results/SHA256SUMS. Проверка полной поставки — '
            'python check_and_pack.py <путь к архиву ядра> <путь к новому ZIP за пределами EV1_results>.\n')
    with ZipFile(output) as archive:
        assert archive.testzip() is None
    print('8 receipt hashes, 20 summary rows, 1962 primary assignments, 64 full replays, XLSX and ZIP OK')
    print(output.name,output.stat().st_size,checksum(output))


if __name__=='__main__':
    pack(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
