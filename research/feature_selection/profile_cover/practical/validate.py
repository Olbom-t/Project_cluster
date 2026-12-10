"""Final evaluation, using the existing path and fit functions unchanged."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path.insert(0,str(P))
from evaluate import load,old,measure,chance,data_draw,outer_seed,IDS
from cover_profiles import fit,path
DUMA={3,5,7,14,17}
def partial(F,cent=None):
    if cent is None:cent=path(F<=.10,int(np.ceil(.9*len(F))))[0]
    cent=np.asarray(cent)
    D=F[:,cent];y=D.argmin(1);idx=np.arange(len(y))
    e=D[idx,y].copy();D[idx,y]=np.inf
    return cent,y,e,D.min(1)-e

def run():
    native=[];rounds=[];profiles=[];assignments=[]
    arc=pd.read_csv(P/'assignments.csv')
    centers=pd.read_csv(P/'profiles.csv').drop_duplicates(['id','group'])
    grids=pd.read_csv(P/'curves.csv')
    past=pd.read_csv(P/'native.csv').set_index('id')
    re=pd.read_csv(P/'replays.csv').set_index(['id','model','rep'])
    for i in IDS:
        keys,x,names,*_=load(i)
        n=len(x);F=old.exact_matrix(x,old.atom(x.shape[1]))
        r=.1 if i in DUMA else .05
        if i in DUMA:
            grid=grids[(grids.id==i)&(grids.radius==r)]
            k=grid.loc[grid.covered>=np.ceil(.9*n),'k'].iloc[0]
            ref,y,e,gap=partial(F,grid.center.iloc[:k].to_numpy())
            q=measure(F,y)
        else:
            c=centers[centers.id==i].sort_values('group')
            ref=pd.Index(keys.source_line).get_indexer(c.source_line)
            a=arc[arc.id==i]
            np.testing.assert_array_equal(keys.source_line,a.source_line)
            y=a.group.to_numpy()-1;e=a.error.to_numpy();gap=a.profile_gap.to_numpy()
            q=past.loc[i,['q','worst','c10','sil','unjustified']].to_dict()
        pp=x[ref]/x[ref].sum(1,keepdims=True)
        passed=e<=r
        allpass=passed.copy()
        counts=np.bincount(y)
        reg=keys[['source_line','uik']].copy().assign(id=i,group=y+1,center_line=keys.source_line.to_numpy()[ref[y]],error=e,margin=gap)
        for g,idx in enumerate(ref):
            members=np.flatnonzero(y==g)
            a,b=np.triu_indices(len(members),1)
            gq=np.quantile(F[members[a],members[b]],.95) if len(a) else np.nan
            profiles.extend(dict(id=i,group=g+1,n=len(members),center_line=keys.source_line.iloc[idx],center_uik=keys.uik.iloc[idx],feature=nm,share=float(v),group_Q95=gq) for nm,v in zip(names,pp[g]))
        rel=[]
        for m in ['hyper','multi']:
            peers=[];changes=[]
            for j in range(4,8):
                seed=outer_seed(i,m,j);raw=data_draw(x,names,seed,m)
                dr=old.exact_matrix(raw,old.atom(raw.shape[1]))
                if i in DUMA:cent,z,err,_=partial(dr)
                else:cent,z,err,_,_=fit(dr)
                delta=abs(err-e);changes.append(delta)
                allpass &= err<=r
                if i==19:
                    saved=re.loc[i,m,j]
                    assert saved.seed==seed and saved.k==len(cent) and np.isclose(err.max(),saved.max_error)
                    stats=saved[['ari','J','weak','exact_profile','near_profile','q','worst','sil','c10']].to_dict()
                else:
                    ari,J,_=chance(y,z,114500+j);peers.append(J)
                    newp=raw[cent]/raw[cent].sum(1,keepdims=True)
                    near=maximum_bipartite_matching(csr_matrix(cdist(pp,newp,'cityblock')*.5<=.05+1e-12),perm_type='column')
                    den=len(ref)+len(cent)
                    stats=dict(ari=ari,J=J.mean(),weak=(J<.5).mean(),near_profile=2*(near>=0).sum()/den,exact_profile=2*len(set(cent)&set(ref))/den,**measure(dr,z))
                rounds.append(dict(id=i,model=m,rep=j,seed=seed,k=len(cent),same_k=len(cent)==len(ref),within=(err<=r).mean(),status_agreement=((err<=r)==passed).mean(),error_change50=np.median(delta),error_change95=np.quantile(delta,.95),**stats))
            js=(arc[arc.id==i]['J_'+m].to_numpy() if i==19 else np.mean(peers,axis=0))
            reg['J_'+m]=js;reg['mean_abs_error_change_'+m]=np.mean(changes,axis=0);rel.append(js)
        reliable=allpass&(gap>0)&(np.minimum(*rel)>=.5)
        reg['in_radius_all']=allpass;reg['reliable_assignment']=reliable
        assignments.append(reg)
        tail=e[~passed]
        native.append(dict(id=i,n=n,k=len(ref),r=r,min_size=counts.min(),max_size=counts.max(),within=passed.mean(),tail_n=len(tail),tail_median=np.median(tail) if len(tail) else np.nan,tail_q95=np.quantile(tail,.95) if len(tail) else np.nan,max_error=e.max(),error50=np.median(e),error95=np.quantile(e,.95),margin50=np.median(gap),allpass=allpass.mean(),reliable=reliable.mean(),**q))
        print(i,flush=True)
    for name,obj in [('native',native),('replays',rounds),('profiles',profiles),('assignments',pd.concat(assignments))]:
        pd.DataFrame(obj).to_csv(HERE/(name+'.csv'),index=False,na_rep='NA')
if __name__=='__main__':run()
