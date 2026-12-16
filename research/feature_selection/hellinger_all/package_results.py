"""Check stored tables and package reproducible experiment inputs without recomputing fits."""
from pathlib import Path
import zipfile,shutil,hashlib
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
R=P/'results'
OUT=Path('/workspace/shared/downloads')
OUT.mkdir(exist_ok=True,parents=True)
s=pd.read_csv(R/'summary.csv',dtype={'mask':str}).set_index(['id','v'])
t=pd.read_csv(R/'trials.csv',dtype={'mask':str})
u=pd.read_csv(R/'uik.csv.gz',dtype={'uik':str})
g=pd.read_csv(R/'groups.csv')
assert len(u)==212180 and not u.duplicated(['id','v','source_line']).any()
assert (u.groupby(['id','v','group']).size()==g.set_index(['id','v','group']).n).all()
assert np.allclose(u.groupby(['id','v']).reliable.mean(),s.reliable)
assert t.seed.nunique()==192 and t.groupby('seed').size().eq(5).all()
for (i,v),x in t.groupby(['id','v']):
    a=s.loc[(i,v)]
    assert all(sum(map(int,z.split()))==a.n for z in x.sizes)
    assert (x['same'].values==(x['mask']==a['mask']).values).all()
    assert (x['same_k'].values==(x.k==a.k).values).all()
    for model,z in x.groupby('model'):
        assert len(z)==4
        for key in ('ari','J','same','same_k','dim','k'):
            assert np.isclose(z[key].mean(),a[key+model],equal_nan=True)
for i in range(1,25):
    d=P/str(i)
    for j in range(9):
        with np.load(d/f'run{j}.npz') as raw:
            assert raw['ys'].shape==(5,s.loc[(i,1),'n'])
            if not j:assert np.array_equal(raw['ys'][3],raw['ys'][4])
files=list(P.glob('*.py'))+[P/'registry.csv',P/'README.md',P/'requirements.txt']+list(R.glob('*'))
files+=[P.parent/'hellinger_selection'/path for path in ('PROTOCOL.md','experiment.py','routines.py','noise_tree.py','frozen.py','7/bank.csv','7/native.npz','7/tree.npy')]
for i in range(1,25):
    d=P/str(i)
    files.extend([d/'input.csv',d/'bank0.csv',d/'base.npz',d/'tree_bank.csv',*d.glob('run*.npz'),*d.glob('scores*.csv')])
with zipfile.ZipFile(OUT/'Hellinger_all.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    sums=[]
    for f in sorted(files):
        name=str(f.relative_to(P.parent))
        z.write(f,name)
        sums.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+name)
    z.writestr('SHA256SUMS.txt','\n'.join(sums)+'\n')
with zipfile.ZipFile(OUT/'Hellinger_all.zip') as z:assert z.testzip() is None
for src,fn in [(R/'Hellinger_all.xlsx','Hellinger_all.xlsx'),(R/'Figures.pdf','Hellinger_all.pdf'),(P/'README.md','Hellinger_all.md')]:
    shutil.copyfile(src,OUT/fn)
print('Verified',len(files),'files')
