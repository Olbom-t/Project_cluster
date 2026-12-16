from pathlib import Path
import numpy as np,pandas as pd,sys,json,traceback
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
A=P.parent
sys.path[:0]=[str(A/'hellinger_selection'),str(A/'dimensional_selection')]
import dimension_fit as df
import recommend as rec
import frozen as f
def new(i,x,names,cfg,lab,root):
    d=x.shape[1];atoms=f.atom(d);F=f.exact_matrix(x,atoms)
    cache={atoms:lab}
    def labels(s):
        if s not in cache:cache[s]=f.fit(f.exact_matrix(x,s),cfg)[0]
        return cache[s]
    def vals(s):
        g=f.measure(F,labels(s));return np.array([g[t] for t in ('q','c10','sil')])
    base=vals(atoms);e=[];single={}
    for j in range(d):
        s=tuple(a for a in atoms if a!=1<<j)
        single[j]=v=vals(s)-base
        e.append(dict(operation='omit_one',s=df.old.name(s),delta_Q=v[0],delta_C=v[1],delta_sil=v[2]))
    for j,h in combinations(sorted(np.argsort((x/x.sum(1,keepdims=True)).mean(0),kind='stable')[:4]),2):
        s=tuple(a for a in atoms if a not in (1<<j,1<<h))
        e.append(dict(operation='omit_pair',s=df.old.name(s),interaction_delta_Q=vals(s)[0]-base[0]-single[j][0]-single[h][0]))
    pool=df.nominate(x,pd.DataFrame(e))
    rows=[];labs={}
    for mask,tag in {'FULL':['full'],**pool}.items():
        s=atoms if mask=='FULL' else df.old.spec(mask)
        labs[mask]=y=labels(s)
        g=f.measure(F,y)
        rows.append(dict(mask=mask,methods='|'.join(tag),dim=df.dimension(s,d),alg=cfg[0],k=cfg[1],loss=df.maxloss(F,f.exact_matrix(x,s)) if s!=atoms else 0,**g))
    del F
    repeats=[]
    for h,m in enumerate(['hyper','multi']):
        for j in range(4):
            ref=pd.read_csv(root/f'outer/{i:02}_{m}_{j:02}.csv').query("mode=='joint'").iloc[0]
            raw=f.data_draw(x,names,8121000+i*1000+j+100000*h,m)
            for mask,y in labs.items():
                s=atoms if mask=='FULL' else df.old.spec(mask)
                z=f.fit(f.exact_matrix(raw,s),(ref.alg,int(ref.k)))[0]
                ari=f.overlap(y,z)[0]
                if mask=='FULL':assert abs(ari-ref.ari)<1e-8,(ari,ref.ari)
                repeats.append(dict(mask=mask,model=m,ari=ari))
    bank,sel=rec.select(rec.dimensions(pd.DataFrame(rows),pd.DataFrame(repeats)))
    mask=sel[sel.winner]['mask'].iloc[0]
    return bank,mask,labs[mask]
def export(i):
    path=P/str(i);path.mkdir(exist_ok=True)
    if (path/'base.npz').exists():return
    if i<=20:
        keys,x,names,*_=df.load(i);root=df.real_dir(i)
        dec=pd.read_csv(root/f'decisions/{i:02}.csv').query("mode=='default'").iloc[0]
        cfg=(dec.alg,int(dec.k))
        lab=pd.read_csv(root/f'labels/{i:02}.csv').full.to_numpy()-1
        data=pd.concat([keys,pd.DataFrame(x,columns=names)],axis=1)
        folder=A/'dimensional_selection/results'/str(i)
        if folder.exists():
            table=pd.read_csv(A/'dimensional_selection/tables/assignments.csv',dtype={'practical_mask':str})
            mask=table[table.id==i].practical_mask.iloc[0]
            bank=pd.read_csv(folder/'native.csv',dtype={'mask':str})
            with np.load(folder/'labels.npz') as arc:
                np.testing.assert_array_equal(lab,arc['FULL']);sel=arc[mask]
        else:
            bank,mask,sel=new(i,x,names,cfg,lab,root)
    else:
        folder=A/f'dimensional_validation/results/{i}'
        data=pd.read_csv(A/f'dimensional_validation/normalized/{i}.csv')
        bank=pd.read_csv(folder/'candidates.csv',dtype={'mask':str})
        out=json.loads((folder/'outcome.json').read_text())
        assert out['production']=='FULL'
        mask=out['recommendation']
        ll=pd.read_csv(folder/'labels.csv')
        lab=ll.strict.to_numpy()-1;sel=ll.practical.to_numpy()-1
    bank=bank.sort_values('mask',key=lambda a:a!='FULL',kind='stable').copy()
    bank['practical']=bank['mask']==mask
    anchors=pd.read_csv(A/'integrated_selection/sufficiency/results/native.csv').query("id==@i and anchor")
    if len(anchors):
        bank=pd.concat([bank,pd.DataFrame({'mask':anchors['mask'],'methods':'anchor','practical':False})])
    bank.to_csv(path/'bank0.csv',index=False)
    data.to_csv(path/'input.csv',index=False)
    assert bank.practical.sum()==1 and len(data)==len(sel)==len(lab)
    np.savez_compressed(path/'base.npz',full=lab,sel=sel)
    print(i,len(lab),mask,flush=True)
def go(i):
    try:export(i)
    except Exception:print('ERROR',i,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(go,[7,5,3,6,2,10,14,16,17,19,21,22,23,24,8,11,4,1,12,13,9,15,18,20]))
