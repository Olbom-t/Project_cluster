from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from noise_tree import fit
HERE=Path(__file__).resolve().parent
AREA=HERE.parent
sys.path.insert(0,str(AREA/'soft_full'))
from experiment_soft import load,old,quality,chance,details,data_draw,outer_seed,margins,pilot_gate,CACHE
from fast_tv import compact_geometry

def evaluate(i):
    keys,x,names,*_=load(i)
    p=AREA/f'soft_full/pilot/{i}'
    dest=HERE/str(i)
    dest.mkdir(exist_ok=True)
    records=[]
    peers={m:[] for m in ['hyper','multi']}
    for model,rep in [('native',-1)]+[(m,j) for m in peers for j in range(4,8)]:
        native=model=='native'
        seed=0 if native else outer_seed(i,model,rep)
        raw=x if native else data_draw(x,names,seed,model)
        y,nodes=fit(raw)
        k=y.max()+1
        F=old.exact_matrix(raw,old.atom(raw.shape[1]))
        if native:
            reference=y
            baseF=F
            (dest/'tree.json').write_text(json.dumps(nodes,indent=1))
        if k>1:
            geom=quality(F,y)
            margin=margins(F,y)
            med=np.median(margin[np.isfinite(margin)])
        else:
            geom=dict(compact_geometry(F,y),sil=np.nan,unjustified=np.nan)
            med=np.nan
        r=dict(arm='core',model=model,rep=rep,seed=seed,k=k,median_margin=med,**geom)
        if native:
            c=pd.read_csv(p/'native.csv').query("arm=='control'").iloc[0].to_dict()
        else:
            ar,J,_=chance(reference,y,114500+rep)
            peers[model].append(J)
            r.update(ari=ar,J=J.mean(),weak=(J<.5).mean())
            c=pd.read_csv(p/'outer.csv').query("arm=='control' and model==@model and rep==@rep").iloc[0].to_dict()
            assert c['seed']==seed
            with np.load(CACHE/str(i)/'ensemble'/f'{model}_{rep}.npz') as ac:
                assert ac['outer']==seed
                cm=margins(F,ac['y'])
                c['median_margin']=np.median(cm[np.isfinite(cm)])
        records.extend([r,dict(c,model=model,rep=rep)])
    df=pd.DataFrame(records)
    nat=df.query("model=='native'").set_index('arm')
    draws=df.query("model!='native'")
    gate=pilot_gate(nat,draws,'core') if df.query("arm=='core'").k.min()>1 else dict(passes=False,reason='one group')
    df.to_csv(dest/'comparison.csv',index=False,na_rep='NA')
    (dest/'decision.json').write_text(json.dumps(gate,indent=2))
    rel={m:np.mean(v,axis=0) for m,v in peers.items()}
    if reference.max()>0:
        tab=details(x,baseF,reference,names,keys,rel,'core')
        for field in ['profiles','groups','assignments']:
            tab[field].to_csv(dest/(field+'.csv'),index=False)
    else:
        keys[['source_line','uik']].assign(group=1,J_H=rel['hyper'],J_M=rel['multi']).to_csv(dest/'assignments.csv',index=False)
        pd.DataFrame(dict(feature=names,mean=(x/x.sum(1)[:,None]).mean(0))).to_csv(dest/'profiles.csv',index=False)
    print(i,gate,flush=True)
    return gate['passes']

if __name__=='__main__':
    if evaluate(7):
        evaluate(5)
        evaluate(19)
