"""Full cohort driver. Fixed baseline settings and dynamic tree, per Hellinger_a18."""
from pathlib import Path
import numpy as np,pandas as pd,sys,time,traceback
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
A=P.parent
sys.path.insert(0,str(A/'hellinger_selection'))
import experiment as E
from experiment import f,fit,MODELS,spec,votes
def data(i):
    path=P/str(i)
    df=pd.read_csv(path/'input.csv')
    arc=pd.read_csv(path/'bank0.csv',dtype={'mask':str})
    assert arc.iloc[0]['mask']=='FULL'
    mask=arc.loc[arc.practical,'mask'].iloc[0]
    return path,df.iloc[:,2:].to_numpy(),list(df.columns[2:]),arc,mask
def solve(i,j):
    path,x,names,arc,mask=data(i)
    dst=path/f'run{j}.npz'
    if dst.exists():return
    d=x.shape[1]; cfg=(arc.iloc[0].alg,int(arc.iloc[0].k))
    if j:
        seed=1786000000+10000*i+10*((j-1)//4)+(j-1)%4
        x=f.data_draw(x,names,seed,MODELS[(j-1)//4])
    else:seed=0
    D=f.exact_matrix(x,f.atom(d))
    if i==7 and not j:
        source=A/'hellinger_selection/7'
        bank=pd.read_csv(source/'bank.csv')
        chosen=bank[bank.selected]['mask'].iloc[0]
        with np.load(source/'native.npz') as prev:labs={k:prev[k] for k in prev.files}
        assert set(labs)==set(E.bank(x,arc))
    else:
        bank,labs,ids=E.select_tree(i,x,names,arc,D,j)
        chosen=ids['auto']
    if not j:
        bank.to_csv(path/'tree_bank.csv',index=False)
        fixed=chosen
        with np.load(path/'base.npz') as ny:y0,y1=ny['full'],ny['sel']
    else:
        with np.load(path/'run0.npz') as base:fixed=str(base['chosen'])
        y0=f.fit(D,cfg)[0]
        y1=f.fit(f.exact_matrix(x,spec(mask,d)),cfg)[0] if mask!='FULL' else y0
    if fixed not in labs:labs[fixed]=fit(votes(x,spec(fixed,d)))[0]
    ys=np.stack([y0,y1,labs['FULL'],labs[fixed],labs[chosen]]).astype(int)
    assert all(np.array_equal(np.unique(y),np.arange(y.max()+1)) for y in ys)
    rows=[]
    for a,y in enumerate(ys):
        same=next((k for k in range(a) if np.array_equal(ys[k],y)),None)
        if same is not None:g=rows[same]
        else:
            g=E.stats(D,y,True)[0]
        rows.append(g)
    if not j:
        for idx,m in enumerate(['FULL',mask]):
            base=arc[arc['mask']==m].iloc[0]
            for k in ['q','worst','sil','c10']:
                if pd.notna(base[k]):assert abs(rows[idx][k]-base[k])<1e-8,(m,k,rows[idx][k],base[k])
    pd.DataFrame(rows).to_csv(path/f'scores{j}.csv',index=False)
    np.savez_compressed(dst,ys=ys,seed=seed,chosen=chosen,fixed=fixed,mask=mask)
    print(i,j,len(bank),chosen,list(ys.max(1)+1),flush=True)
def go(i):
    try:
        start=time.monotonic()
        for j in range(9):solve(i,j)
        print('DONE',i,round(time.monotonic()-start,1),flush=True)
    except Exception:print('ERROR',i,traceback.format_exc(),flush=True)
if __name__=='__main__':
    ids=[int(a) for a in sys.argv[1:]] or [5,7,3,6,14,2,16,19,17,10,23,24,21,22,11,8,4,1,13,12,18,9,15,20]
    with ProcessPoolExecutor(2) as pool:list(pool.map(go,ids))
