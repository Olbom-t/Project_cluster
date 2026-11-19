"""Check the catalogue contract, published deliverables and three-point chain regression."""
from pathlib import Path
import re,json,hashlib
from zipfile import ZipFile
import pandas as pd
from openpyxl import load_workbook
from method import *

for p in ('REPORT.md','RESULTS.md','RUN.md','PILOT.md'):
    for name in re.findall(r'\]\(([^)]+)\)',(ROOT/p).read_text()):
        assert (ROOT/name).exists(),(p,name)
numeric=dict((l.split(maxsplit=1)[1],l.split()[0]) for l in (ROOT/'pilot_numeric.sha256').read_text().splitlines())
for line in (ROOT/'frozen.sha256').read_text().splitlines():
    digest,path=line.split(maxsplit=1)
    if path in numeric:
        data=pd.read_csv(ROOT/path).drop(columns='seconds').to_csv(index=False,float_format='%.10g').encode()
        assert hashlib.sha256(data).hexdigest()==numeric[path]
    else:assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
a=Array(np.array([[.5,.5],[.54,.46],[.58,.42]]))
for alg in ['tree','graph']:
    z=a.partition(a.full,alg,2)
    assert np.sum(z>=0)==2 and a.stats(z)[0]['worst']==1
    assert np.all(a.partition(a.full,alg,5)==-1)
s=pd.read_csv(ROOT/'summary.csv')
assert s.n.sum()==29743 and (s.bad==0).all() and (s.worst>=.9-TOL).all()
assert (s.covered+s.unassigned==s.n).all()
assert (s.upper_min5+TOL>=s.coverage).all()
with ZipFile(ROOT/'TABLES.xlsx') as f:assert f.testzip() is None
w=load_workbook(ROOT/'TABLES.xlsx',read_only=True)
assert w['Все назначения'].max_row==29744 and w['Полные повторы'].max_row==145
print('Validated reports, freeze, coverage bounds, workbook and all 29743 assignments.')
