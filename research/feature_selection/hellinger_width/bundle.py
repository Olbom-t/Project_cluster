from pathlib import Path
import numpy as np,pandas as pd,zipfile,shutil
from tables import R,g,a,b,c,d,p,f,s
from measure import P,A
out=Path('/workspace/shared/downloads')
out.mkdir(parents=True,exist_ok=True)
assert len(g)==62 and g.n.sum()==22182 and len(s)==48 and len(f)==868
assert len(p)==sum(a.k*(a.k-1)//2) and p.adj.sum()==42
ids=list(a.index)
assert all(a.k==b.k) and not b.ties.sum()
assert np.allclose(f.groupby(['id','g']).part.sum(),g.pair_mean)
assert np.allclose(f.groupby(['id','g']).fraction.sum(),1)
assert np.allclose(f.groupby(['id','g'])[['mean','medoid']].sum(),100)
assert np.allclose(g.groupby('id').between.sum(),a.explained)
assert np.allclose(g.groupby('id').within.sum(),1-a.explained)
assert np.allclose(g.groupby('id').n.sum(),a.n)
q=pd.read_csv(R/'uik.csv.gz');assert len(q)==22182 and not q.duplicated(['id','source_line']).any()
assert np.allclose(q.groupby(['id','g']).radius.quantile(.95),g.r_q95)
assert np.allclose(q.groupby('id').radius.mean(),a.r_mean)
assert np.allclose(g.groupby('id').pair_q95.max(),a.worst)
assert (q.radius>20).sum()==742 and (q.radius>15).sum()==2166 and g.minchanges.sum()==8084
inputs=[A/str(i)/file for i in ids for file in ['input.csv','groups.csv',*[f'run{j}.npz' for j in range(9)]]]
base='Hellinger_width'
with zipfile.ZipFile(out/(base+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
    for x in [*inputs,P.parent/'density_structure/REPORT.md',*P.glob('*.py'),*R.glob('*'),P/'README.md']:
        z.write(x,str(x.relative_to(P.parent)))
    z.writestr('hellinger_all/results/summary.csv',pd.read_csv(A/'results/summary.csv',dtype={'mask':str}).query('id in @ids').to_csv(index=False))
with zipfile.ZipFile(out/(base+'.zip')) as z:assert z.testzip() is None
for ext in ('xlsx','pdf'):shutil.copyfile(R/('Width.'+ext),out/(base+'.'+ext))
print('Checked 62 groups, 868 party profiles, 165 pairs and 22,182 assignments.')
