from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from cover_profiles import fit,frontier
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'dispersion_tree'))
from archived import load,old,quality,chance,details,data_draw,outer_seed,margins,compact_geometry
IDS=(2,3,5,6,7,10,14,16,17,19)

def measure(F,y):
    return quality(F,y) if y.max() else dict(**compact_geometry(F,y),sil=np.nan,unjustified=np.nan)

def replay(refs,assign):
    outer=[]
    for i,(ref,labs,pr) in refs.items():
        keys,x,names,*_=load(i)
        meanJ={}
        for m in ['hyper','multi']:
            peers=[]
            for j in range(4,8):
                seed=outer_seed(i,m,j)
                raw=data_draw(x,names,seed,m)
                F=old.exact_matrix(raw,old.atom(raw.shape[1]))
                cent,y,e,_,_=fit(F)
                ari,J,_=chance(labs,y,114500+j)
                pp=raw[cent]/raw[cent].sum(1,keepdims=True)
                cross=cdist(pr,pp,'cityblock')*.5
                match=maximum_bipartite_matching(csr_matrix(cross<=.05+1e-12),perm_type='column')
                den=len(ref)+len(cent)
                peers.append(J)
                outer.append(dict(id=i,model=m,rep=j,seed=seed,k=len(cent),within5=(e<=.05).mean(),max_error=e.max(),
                                  ari=ari,J=J.mean(),weak=(J<.5).mean(),exact_profile=2*len(set(ref)&set(cent))/den,
                                  near_profile=2*(match>=0).sum()/den,**measure(F,y)))
            meanJ[m]=np.mean(peers,axis=0)
        for tab in assign:
            if tab.id.iloc[0]==i:
                for m,v in meanJ.items():tab['J_'+m]=v
    return outer

def run():
    native=[];outer=[];curves=[];bounds=[];assign=[];profiles=[];refs={}
    for i in IDS:
        keys,x,names,*_=load(i)
        F=old.exact_matrix(x,old.atom(x.shape[1]))
        local=[]
        for r in [.025,.05,.075,.10]:
            curve,b,prefix=frontier(F,r)
            for rec in curve:
                rec['source_line']=keys.source_line.iloc[rec['center']]
            curves.extend(dict(id=i,**v) for v in curve)
            local.extend(b)
            if r==.05:inner=prefix
        bounds.extend(dict(id=i,**v) for v in local)
        cent,y,e,rival,gap=fit(F,inner=inner);sizes=np.bincount(y)
        lower=max(row['lower'] for row in local if (row['radius'],row['target']) in [(.05,.9),(.1,1.)])
        q=measure(F,y)
        margin=margins(F,y) if len(cent)>1 else np.full(len(y),np.nan)
        native.append(dict(id=i,n=len(x),k=len(cent),lower=lower,within5=(e<=.05).mean(),
            max_error=e.max(),median_error=np.median(e),q95_error=np.quantile(e,.95),singletons=(sizes==1).sum(),**q))
        assign.append(keys[['source_line','uik']].assign(id=i,group=y+1,error=e,outside5=e>.05,
            rival=rival+1 if len(cent)>1 else np.nan,profile_gap=gap if len(cent)>1 else np.nan,group_margin=np.where(np.isfinite(margin),margin,np.nan)))
        p=x/x.sum(1,keepdims=True)
        profiles.append(pd.DataFrame(p[cent],columns=names).assign(id=i,group=np.arange(len(cent))+1,n=sizes,
            source_line=keys.source_line.iloc[cent].to_numpy(),uik=keys.uik.iloc[cent].to_numpy()).melt(
                id_vars=['id','group','n','source_line','uik'],var_name='feature',value_name='share'))
        if i in (5,7,19):refs[i]=(cent,y,p[cent])
        print(native[-1],flush=True)
    records=pd.DataFrame(native)
    records.to_csv(P/'native.csv',index=False)
    if any(v['id'] in (3,5,7,14,17) and 2<=v['k']<=80 and v['sil']>0 for v in native):
        outer=replay(refs,assign)
    for f,rows in [('curves',curves),('bounds',bounds),('replays',outer)]:
        pd.DataFrame(rows).to_csv(P/(f+'.csv'),index=False)
    pd.concat(assign).to_csv(P/'assignments.csv',index=False,na_rep='NA')
    pd.concat(profiles).to_csv(P/'profiles.csv',index=False)
if __name__=='__main__':run()
