"""Describe the geometry-selected profile under the frozen structural rule, with no deployment decision."""
from run import ev,D
from structure12 import evaluate, flat, setting, key, old, np, pd
records=[]
for i in range(13,21):
    orig=pd.read_csv(D/'runs/decisions'/f'{i}.csv').query("mode=='default'").iloc[0]
    a=pd.read_csv(D/'runs/A'/f'{i}.csv',dtype={'s':str}).iloc[0]
    f,c,names=ev.load(str(i)); config=(orig.alg,int(orig.k))
    if a.dim==len(names)-1:
        for mode in ['fixed','adaptive']:
            records.append(dict(id=i,mode=mode,alg=orig.alg,k=orig.k,s=a.s,q=orig.q,c10=orig.c10,ARI_base=1.,delta_q=0.,delta_C10=0.,panel_H=orig.H,panel_M=orig.M))
        continue
    c,order=old.canonical(c,names)
    mask=old.remap(old.spec(a.s),np.argsort(order))
    assert old.remap(mask,order)==old.spec(a.s)
    rows,labs=evaluate(c,mask)
    ref=pd.read_csv(D/'runs/labels'/f'{i}.csv').full.to_numpy()-1
    for mode,r in [('fixed',next(r for r in rows if key(r)==config)),('adaptive',setting(rows)[0])]:
        records.append(dict(id=i,mode=mode,alg=r['alg'],k=r['k'],s=a.s,q=r['q'],c10=r['c10'],
                            ARI_base=old.overlap(ref,labs[key(r)])[0],delta_q=r['q']-orig.q,delta_C10=r['c10']-orig.c10,panel_H=r['H'],panel_M=r['M']))
(D/'tables').mkdir(exist_ok=True)
pd.DataFrame(records).to_csv(D/'tables/A_vs_full.csv',index=False,encoding='utf-8-sig')
