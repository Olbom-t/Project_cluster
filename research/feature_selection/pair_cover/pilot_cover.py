from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from cover import fit
HERE=Path(__file__).resolve().parent
AREA=HERE.parent
sys.path.insert(0,str(AREA/'soft_full'))
from experiment_soft import load,old,quality,chance,details,data_draw,outer_seed,margins,CACHE
from fast_tv import compact_geometry

def group_risks(F,y):
    out=[]
    for g in np.unique(y):
        ix=np.flatnonzero(y==g)
        a,b=np.triu_indices(len(ix),1)
        distances=F[ix[a],ix[b]]
        out.append(dict(group=int(g)+1,n=len(ix),pairs=len(a),bad=int((distances>.10).sum()),R=(distances>.10).mean() if len(a) else np.nan))
    return pd.DataFrame(out)

def run():
    keys,x,names,*_=load(7)
    archive=pd.read_csv(AREA/'robust_code/7/comparison.csv')
    records=archive.to_dict('records')
    peers={m:[] for m in ['hyper','multi']}
    for m,j in [('native',-1)]+[(m,j) for m in peers for j in range(4,8)]:
        nat=m=='native'
        seed=0 if nat else outer_seed(7,m,j)
        raw=x if nat else data_draw(x,names,seed,m)
        F=old.exact_matrix(raw,old.atom(raw.shape[1]))
        y,info=fit(raw,F);k=len(np.unique(y))
        groups=group_risks(F,y)
        geom=quality(F,y) if k>1 else dict(**compact_geometry(F,y),sil=np.nan,unjustified=np.nan)
        margin=margins(F,y) if k>1 else np.full(len(y),np.nan)
        r=dict(arm='cover',model=m,rep=j,seed=seed,k=k,**geom,
               empirical=groups.loc[groups.R<=.05,'n'].sum()/len(y),worst_R=groups.R.max(),
               min_size=groups.n.min(),largest=groups.n.max(),remainder=info['remainder'],
               median_margin=np.nanmedian(margin) if k>1 else np.nan)
        if nat:
            ref=y;baseF=F
            raw_groups=groups.assign(core_n=info['core_sizes'] or [0])
            (HERE/'initial.json').write_text(json.dumps(info))
            # Calculate empirical rates of the two saved controls under the identical pair definition.
            for arm,path in [('core',AREA/'robust_code/7/assignments.csv'),('control',AREA/'soft_full/pilot/7/assignments.csv')]:
                a=pd.read_csv(path)
                if arm=='control':a=a.query("arm=='control'")
                np.testing.assert_array_equal(keys.source_line,a.source_line)
                gr=group_risks(F,a.group.to_numpy()-1)
                row=next(v for v in records if v['arm']==arm and v['model']=='native')
                row.update(empirical=gr.loc[gr.R<=.05,'n'].sum()/len(y),worst_R=gr.R.max(),
                           min_size=gr.n.min(),largest=gr.n.max())
            orig=next(v for v in records if v['arm']=='core' and v['model']=='native')
            proceed=bool(k>=2 and r['sil']>0 and (r['c10']-orig['c10']>=.05-1e-12 or orig['q']-r['q']>=.01-1e-12 or orig['worst']-r['worst']>=.01-1e-12))
            (HERE/'screen.json').write_text(json.dumps(dict(replays=proceed)))
        else:
            ari,J,_=chance(ref,y,114500+j)
            peers[m].append(J)
            r.update(ari=ari,J=J.mean(),weak=(J<.5).mean())
        records.append(r);print(m,j,k,r['q'],r['c10'],r['sil'],flush=True)
        if nat and not proceed:break
    pd.DataFrame(records).to_csv(HERE/'comparison.csv',index=False,na_rep='NA')
    rel={m:np.mean(v,axis=0) if v else np.full(len(x),np.nan) for m,v in peers.items()}
    if len(raw_groups)>1:
        out=details(x,baseF,ref,names,keys,rel,'cover')
        out['groups']=out['groups'].merge(raw_groups.drop(columns='n'),on='group')
    else:
        out=dict(assignments=keys[['source_line','uik']].assign(group=1),groups=raw_groups,profiles=pd.DataFrame(dict(feature=names,mean=(x/x.sum(1,keepdims=True)).mean(0))))
    for field in ['profiles','groups','assignments']:out[field].to_csv(HERE/(field+'.csv'),index=False,na_rep='NA')

if __name__=='__main__':run()
