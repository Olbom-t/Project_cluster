"""Transport audited EV1 inputs to frozen modules. No change to the selectors."""
from pathlib import Path
import sys, time, json, resource, hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'v12'))
import study,features12,replay12,diagnostics12
from structure12 import old,np,pd,key

def load(code):
    path=ROOT/'normalized'/f'{code}.csv'
    reg=pd.read_csv(ROOT/'registry.csv').set_index('id').loc[int(code)]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==reg.normalized_sha256
    f=pd.read_csv(path,dtype={'uik':str})
    counts=f.iloc[:,2:].to_numpy()
    old.validate(counts)
    return f,counts,[k.removeprefix('votes | ') for k in f.columns[2:]]
for mod in (study,features12,replay12,diagnostics12):mod.OUT=ROOT/'runs'
old.data=load

def task(args):
    i,m,j=args;code=str(i);tag=f'{i}_{m}_{j:02}' if m else code
    start=time.monotonic()
    f,c,ids=load(code)
    if m:
        canon,order=old.canonical(c,ids)
        x=old.draw(canon,8121000+i*1000+100000*(m=='multi')+j,m)
        counts=x[:,np.argsort(order)]
    else:counts=c
    tr=old.Pipeline(counts,ids)
    choice=tr.run(assignments_only=True)['A']
    mask=tr.external(choice[0])
    a=dict(s=old.name(mask),dim=old.coords(mask,len(ids)),**tr.obs(choice[0]))
    study.save('A',tag,[a])
    del tr
    if not m:
        study.historic(i)
        features12.run(i)
        diagnostics12.grid_diag(i)
    else:
        study.outer(i,m,j)
        replay12.replay(i,m,j)
        b=pd.read_csv(study.OUT/'B_choices'/f'{tag}.csv',dtype={'s':str}).query("mode=='adaptive'").iloc[0]
        s=old.spec(b.s); y=old.fit(old.exact_matrix(counts,s),(b.alg,int(b.k)))[0]
        ref=pd.read_csv(study.OUT/'B_labels'/f'{code}_adaptive.csv').label.to_numpy()-1
        ari,peer,g=study.chance(ref,y,91000+j)
        assert abs(ari-b.ari_procedure)<1e-12
        study.save('B_groups',tag,[dict(group=l+1,J=v) for l,v in enumerate(g)])
        d=study.OUT/'B_peers';d.mkdir(exist_ok=True);np.save(d/f'{tag}.npy',peer)
    study.save('timing',tag,[dict(seconds=time.monotonic()-start,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)])
    return tag
if __name__=='__main__':
    i=int(sys.argv[1]);task((i,None,0))
    with ProcessPoolExecutor(2) as ex:
        fs=[ex.submit(task,(i,m,j)) for j in range(32) for m in ('hyper','multi') if not (study.OUT/'timing'/f'{i}_{m}_{j:02}.csv').exists()]
        for f in as_completed(fs):print(f.result(),flush=True)
