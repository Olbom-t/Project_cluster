"""Verify manifests and scientific deliveries, then write the receipt-two download bundle."""
import hashlib
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from intake2 import D,P,loadcsv,sha,Path
sys.path.insert(0,str(P/'validation_12'))
from verify_freeze import check
PREFIX=Path('Project_cluster/research/feature_selection')
def verify(out):
    core=out/'Project_cluster_structure_12.zip'
    check(core,P/'validation_12')
    with ZipFile(core) as z:
        for n in z.namelist():
            if n.endswith(('.py','.json','.md','.txt')):
                assert sha(z.read(n))==sha((D.parents[3]/n).read_bytes()),n
    entries=loadcsv(D/'registry.csv')
    assert [int(r['id']) for r in entries]==list(range(13,21))
    assert all(sha((D/'original'/r['file']).read_bytes())==r['sha256'] and
               sha((D/'corrected'/r['file']).read_bytes())==r['corrected_sha256'] and
               sha((D/'normalized'/(r['id']+'.csv')).read_bytes())==r['normalized_sha256'] and
               sha((P/'EV1_results/original'/r['file']).read_bytes())==r['first_sha256'] for r in entries)
    sources=loadcsv(D/'external_sources.csv')
    assert all(sha((D/'reference'/(r['year']+'.csv.zip')).read_bytes())==r['sha256_public_zip'] for r in sources)
    assert sum(int(r['control_mismatches']) for r in sources)==2
    assert len(loadcsv(D/'external_row_check.csv'))==8991
    assert (D/'normalized/14.csv').read_bytes()==(P/'EV1_results/normalized/14.csv').read_bytes()
    replays=pd.read_csv(D/'tables/replays.csv')
    assert len(replays)==replays.seed.nunique()==512
    for row in replays.itertuples():
        assert row.seed==8121000+1000*row.ID+100000*(row.model=='multi')+row.rep
    summary=pd.read_csv(D/'tables/summary_20.csv')
    assert list(summary.ID)==list(range(1,21))
    ext=summary.loc[summary.ID>=13]
    assert len(ext)==8 and ext.УИК.sum()==8990
    for i in range(13,21):
        target={f'{i}_{model}_{j:02}' for model in ('hyper','multi') for j in range(32)}
        for directory in ('A','B_choices','timing','outer','B_groups','B_peers','peers'):
            assert {p.stem for p in (D/'runs'/directory).glob(f'{i}_*')}==target
        original=pd.read_csv(D/'normalized'/f'{i}.csv')
        labels=pd.read_csv(D/'runs/B_labels'/f'{i}_adaptive.csv')
        assert labels.uik.is_unique and labels.label.notna().all() and original[['source_line','uik']].equals(labels[['source_line','uik']])
    assert not set(summary.iloc[:12].выборка)&set(ext.выборка)
    assert sum(ext.C10_достигнут)==4 and ext.query("массив.str.contains('президент')",engine='python').C10_достигнут.all()
    wb=load_workbook(D/'EV1_20.xlsx',read_only=True)
    for name,n in [('Сравнение 20',20),('Метки УИК',8990),('512 повторов',512),('Эталонные архивы',8),('УИК вне поставки',19)]:
        assert wb[name].max_row==n+1
    wb.close()
    results=sorted(p for p in D.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in {'SHA256SUMS','progress.log'})
    (D/'SHA256SUMS').write_text(''.join(f'{sha(p.read_bytes())}  {p.relative_to(D)}\n' for p in results),encoding='utf-8')
    zipname=out/'EV1_validation_results.zip'
    with ZipFile(zipname,'w',ZIP_DEFLATED,compresslevel=6) as arch:
        for p in [*results,D/'SHA256SUMS',D/'progress.log']:
            arch.write(p,(PREFIX/D.name/p.relative_to(D)).as_posix())
        arch.writestr('README.txt',
        'Основные файлы — Project_cluster/research/feature_selection/EV1_receipt2/REPORT.md и EV1_20.xlsx.\n'
        'Для воспроизведения из ZIP скачайте также пакет первой поставки Project_cluster_EV1_results.zip. '
        'Распакуйте его и вложенный Project_cluster_structure_12.zip в тот же родительский каталог. '
        'Следуйте инструкциям в разделе «Воспроизведение и затраты» отчёта второй поставки.\n'
        'Все строки, использованные для проверки происхождения, доступны в исходных сжатых reference/2021.csv.zip и reference/2024.csv.zip.\n')
    with ZipFile(zipname) as arch:assert arch.testzip() is None
    shutil.copy2(D/'EV1_20.xlsx',out/'EV1_20.xlsx')
    shutil.copy2(D/'REPORT.md',out/'EV1_validation_report.md')
    shutil.copy2(D/'INTAKE.md',out/'EV1_validation_intake.md')
    print('Verified 8 sources, 8990 assignments, 512 distinct EV1 draws, 20 summary rows, workbook, ZIP.')
    print(zipname.stat().st_size,sha(zipname.read_bytes()))
if __name__=='__main__':verify(Path(sys.argv[1]))
