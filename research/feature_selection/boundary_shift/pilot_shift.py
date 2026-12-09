"""Paired boundary pilot with a registered expansion gate."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from correct import adjust
HERE=Path(__file__).resolve().parent
AREA=HERE.parent
sys.path.insert(0,str(AREA/'soft_full'))
from experiment_soft import load,old,quality,chance,details,data_draw,outer_seed,margins
sys.path.insert(0,str(AREA/'robust_code'))
from noise_tree import fit

def run(i):
    dest=HERE/str(i)
    dest.mkdir(exist_ok=True)
    source=AREA/'robust_code/7' if i==7 else dest
    archive=pd.read_csv(source/'comparison.csv').query("arm=='core'").set_index(['model','rep'])
    keys,x,names,*_=load(i)
    rows=[]; logs=[]; peers={m:[] for m in ['hyper','multi']}
    for m,j in [('native',-1)]+[(m,j) for m in peers for j in range(4,8)]:
        native=m=='native'
        base=archive.loc[m,j].to_dict()
        seed=0 if native else outer_seed(i,m,j)
        assert base['seed']==seed
        raw=x if native else data_draw(x,names,seed,m)
        F=old.exact_matrix(raw,old.atom(raw.shape[1]))
        if native:
            a=pd.read_csv(source/'assignments.csv')
            np.testing.assert_array_equal(a.source_line,keys.source_line)
            y=a.group.to_numpy()-1
            baseF=F
        else:y,_=fit(raw)
        z,log=adjust(raw,F,y)
        moved=int((y!=z).sum())
        assert len(np.unique(z))==len(np.unique(y))==base['k']
        if native:
            ref=z; raw_y=y
        else:
            check_ar,_,_=chance(raw_y,y,114500+j)
            assert np.isclose(check_ar,base['ari'])
        if moved:
            gap=margins(F,z)
            metrics=dict(**quality(F,z),median_margin=np.median(gap[np.isfinite(gap)]))
        else:
            metrics={k:base[k] for k in ['q','c10','bigq','worst','sil','unjustified','median_margin']}
        assert all(metrics[k]<=base[k]+1e-10 for k in ['q','worst'])
        if not native:
            ari,J,_=chance(ref,z,114500+j)
            metrics.update(ari=ari,J=J.mean(),weak=(J<.5).mean())
            peers[m].append(J)
        rows.append(dict(arm='shift',id=i,k=base['k'],model=m,rep=j,seed=seed,moved=moved,**metrics))
        logs.extend(dict(model=m,rep=j,**r) for r in log)
    data=pd.DataFrame(rows)
    data.to_csv(dest/'shift.csv',index=False,na_rep='NA')
    pd.DataFrame(logs).to_csv(dest/'edges.csv',index=False,na_rep='NA')
    a=keys[['source_line','uik']].copy()
    a['before']=raw_y+1;a['after']=ref+1
    for m,vs in peers.items():a['J_'+m]=np.mean(vs,axis=0)
    a.to_csv(dest/'shift_assignments.csv',index=False)
    if len(np.unique(ref))>1:
        out=details(x,baseF,ref,names,keys,{m:np.mean(v,axis=0) for m,v in peers.items()},'shift')
        for f in ['groups','profiles']:out[f].to_csv(dest/('shift_'+f+'.csv'),index=False)
    d=data.groupby('model').mean(numeric_only=True)-archive.groupby(level='model').mean(numeric_only=True)
    gain=(d[['q','worst']]<=-.01+1e-12).all().any()
    safe=(d[['q','worst']]<=1e-12).all().all() and (d[['c10','sil']]>=-.02-1e-12).all().all() and (d.unjustified<=.02+1e-12).all() and (d.loc[['hyper','multi'],['ari','J']]>=-.02-1e-12).all().all()
    decision={'gain':bool(gain),'safe':bool(safe),'expand':bool(gain and safe)}
    (dest/'shift_decision.json').write_text(json.dumps(decision,indent=2))
    print(i,decision,data[['model','rep','moved','q','worst']].round(5).to_string(index=False),flush=True)
    return decision['expand']
if __name__=='__main__':
    if run(7):
        run(5)
        run(19)
