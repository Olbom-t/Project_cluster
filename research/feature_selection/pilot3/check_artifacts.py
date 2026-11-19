"""Verify public tables, workbook completeness, both versions and all research document links."""
import json
import re
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parent


def main():
    doc=ROOT/'REPORT.md'
    for file in ['REPORT.md','RUN.md','PROTOCOL.md','PILOT_TABLES.md','TRANSFER.md','FINAL_TABLES.md','../EXPERIMENTS.md','../TASK.md','../DECISIONS.md']:
        p=ROOT/file
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' not in link:assert (p.parent/link).exists(),(file,link)
    for folder in (ROOT,ROOT/'revision31'):
        s=pd.read_csv(folder/'summary.csv');checks=pd.read_csv(folder/'verification.csv')
        assert len(s)==len(checks)==12 and s.n.sum()==checks.n.sum()==29743
        assert checks.ok.all() and len(s.file_sha256.unique())==12
        for rec in s.itertuples():
            r=folder/'transfer'/f'{int(rec.id):02d}'
            q=pd.read_csv(r/'groups.csv').query("profile=='final'")
            assert q.n.sum()==rec.n
            assert q[q.n>1].F5.between(0,1).all()
            assert q.loc[(q.n>1)&(q.F5>=.9-1e-12),'n'].sum()==rec.covered
    group=pd.read_csv(ROOT/'revision31'/'representatives.csv')
    assert group.n.sum()==29743
    z=pd.read_csv(ROOT/'scales.csv')
    assert len(z)==12*6*3 and (z.coverage_relative<=z.possible_bound+1e-9).all()
    with ZipFile(ROOT/'TABLES.xlsx') as f: assert f.testzip() is None
    book=load_workbook(ROOT/'TABLES.xlsx',read_only=True)
    assert book['Итоги 12 массивов'].max_row==13 and book['Метки всех УИК'].max_row==29744
    assert book['Повторы проверки'].max_row==961 and book['Представители групп'].max_row==1+len(group)
    assert book['Все варианты переноса'].max_row==1+len(pd.read_csv(ROOT/'revision31'/'all_sizes.csv'))
    print(f'{len(book.sheetnames)} workbook sheets checked, 960 final replicates, 29743 uniquely assigned precincts.')


if __name__=='__main__': main()
