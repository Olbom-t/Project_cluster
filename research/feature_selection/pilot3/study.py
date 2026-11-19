"""Full-array TV analysis. All indices refer to source rows, never to territories."""
import argparse
import hashlib
import json
import time
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cophenet, cut_tree
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot2'))
from shared import read_file, aggregate, parts, mask, codes, TOL
from adaptive import prune
from stability import best_overlap
from screen import mean_optima
from trees import describe

LEVELS = [5,10,15,20,30,50,100]
FRACTIONS = [.99,.95,.8,.6]
SETTINGS=json.loads((HERE/"protocol.json").read_text())
SEED = SETTINGS["seed"]
DEV = {'altai':'Алтайский край_дума.csv','rostov':'Ростовская область_президент.csv'}
TAU = SETTINGS["tau"]


def save(path, rows):
    pd.DataFrame(rows).to_csv(path,index=False,encoding='utf-8-sig',float_format='%.11g')


def draw(counts, fraction, repeat):
    v = counts.sum(1)
    number = np.maximum(1,np.rint(v*fraction).astype(int))
    rng = np.random.default_rng(SEED+repeat)
    changed = np.stack([rng.multivariate_hypergeometric(row,int(s)) for row,s in zip(counts,number)])
    return changed/number[:,None]


def tv(x):
    return pdist(x,'cityblock')*.5


def nearest(matrix,h=10):
    # Partition by row, then resolve ties at the boundary by source row.
    output=np.empty((len(matrix),h),int)
    radii=np.empty(len(matrix))
    for i,row in enumerate(matrix):
        r=row.round(12)
        r[i]=np.inf
        threshold=np.partition(r,h-1)[h-1]
        indices=np.flatnonzero(r<=threshold)
        output[i]=indices[np.lexsort((indices,r[indices]))[:h]]
        radii[i]=threshold
    return output,radii


def graph(p):
    dist=tv(p)
    dense=squareform(dist)
    n=len(p)
    neighbours,radii=nearest(dense)
    return SimpleNamespace(n=n,dist=dist,dense=dense,near=neighbours,radii=radii)


def tree_view(dist, ref, method="complete"):
    n=ref.n
    tree=linkage(dist,method=method)
    left,right=tree[:,:2].astype(int).T
    ids=tree.copy()
    ids[:,2]=np.arange(n-1)
    ancestor=cophenet(ids).astype(np.int32)
    return SimpleNamespace(n=n, tree=tree,left=left,right=right,ancestor=ancestor,
                          size=np.r_[np.ones(n,dtype=int),tree[:,3].astype(int)])


def edge_list(ref, tau):
    n=ref.n
    ix=np.flatnonzero(ref.dist<=tau+TOL)
    # Decode condensed indices only for edges retained.
    starts=np.arange(n,dtype=np.int64)
    starts=starts*(2*n-starts-1)//2
    a=np.searchsorted(starts,ix,side='right')-1
    b=ix-starts[a]+a+1
    degree=np.bincount(a,minlength=n)+np.bincount(b,minlength=n)
    return ix,1/degree[a]+1/degree[b],degree


def attach_edges(tree,ref,tau):
    if not hasattr(ref,"edge_cache"):ref.edge_cache={}
    if tau not in ref.edge_cache:ref.edge_cache[tau]=edge_list(ref,tau)
    ix,weights,degree=ref.edge_cache[tau]
    n=ref.n
    node=tree.ancestor[ix]
    e=np.r_[np.zeros(n),np.bincount(node,minlength=n-1)]
    u=np.r_[np.zeros(n),np.bincount(node,weights=weights,minlength=n-1)]
    for i,(x,y) in enumerate(zip(tree.left,tree.right),n):
        e[i]+=e[x]+e[y]
        u[i]+=u[x]+u[y]
    denom=tree.size*(tree.size-1)//2
    tree.f=np.divide(e,denom,out=np.zeros_like(e),where=denom>0)[:,None]
    tree.utility=u[:,None]
    return degree


def adaptive(tree, ref, cap=SETTINGS["primary_cap"], tau=TAU):
    attach_edges(tree,ref,tau)
    c,u,lab=prune(tree,cap,0,SETTINGS["alpha"],ref)
    k=min(range(1,cap+1),key=lambda j:(-c[j],-round(u[j],12),j))
    return lab(k)


def quality(y,ref,tau=TAU,detail=False):
    good=0; cov=0; total=0; close=0; worst=1.
    rows=[]
    for j in np.unique(y):
        ix=np.flatnonzero(y==j); n=len(ix)
        r=dict(cluster=j,n=n)
        if n>1:
            block=ref.dense[np.ix_(ix,ix)]
            values=block[np.triu_indices(n,1)]
            edges=np.count_nonzero(values<=tau+TOL)
            f=edges/len(values); worst=min(worst,f)
            if f>=.9-TOL:good+=1;cov+=n
            total+=len(values);close+=edges
            if detail:
                qs=np.quantile(values,[.5,.9,.95],method='inverted_cdf')
                r.update(mean=values.mean(),median=qs[0],q90=qs[1],q95=qs[2],maximum=values.max(),
                         F5=np.mean(values<=TAU+TOL),F=f)
        rows.append(r)
    sizes=np.bincount(y)
    stat=dict(k=len(sizes),singletons=int((sizes==1).sum()),min_size=sizes.min(),
              median_size=np.median(sizes),max_size=sizes.max(),covered=cov,coverage=cov/ref.n,
              good=good,F=close/total if total else np.nan,worst=worst if total else np.nan)
    return stat,rows


def metrics(ref,dist,drop=False):
    loss=ref.dist-dist
    qs=np.quantile(loss,[.95,.99],method='inverted_cdf')
    close=dist<=TAU+TOL; true=ref.dist<=TAU+TOL
    near,_=nearest(squareform(dist))
    original=ref.dense[np.arange(ref.n)[:,None],near]
    out=dict(mean=loss.mean(),q95=qs[0],q99=qs[1],maximum=loss.max(),
             false=int(np.sum(close & ~true)),called=int(close.sum()),true=int(true.sum()),
             recall=(close & true).sum()/true.sum() if true.any() else np.nan,
             risk=(close & ~true).sum()/close.sum() if close.any() else np.nan,
             nearest_exact=np.mean((near[:,:,None]==ref.near[:,None,:]).any(2)),
             near_tie=np.mean(original<=ref.radii[:,None]+TOL),
             near_01=np.mean(original<=ref.radii[:,None]+.001+TOL),
             near_05=np.mean(original<=ref.radii[:,None]+.005+TOL),
             excess=np.maximum(0,original-ref.radii[:,None]).mean())
    return out


def dev_masks(p,key):
    d=p.shape[1]; full=(1<<d)-1
    prior=pd.read_csv(HERE.parent/'pilot2'/'results'/key/'geometry.csv')
    masks=set(prior.loc[prior['repr']=='pool','mask'].astype(int))
    rng=np.random.default_rng(SEED)
    for m in range(1,d-1):
        for _ in range(3):
            masks.add(mask(rng.choice(d,m,replace=False)))
    for i,j in combinations(range(d),2):
        masks.add(full ^ (1<<i) ^ (1<<j))
    return sorted(masks|{full})


def pilot(key, tables):
    start=time.perf_counter()
    out=HERE/'results'/key;out.mkdir(parents=True,exist_ok=True)
    f,counts,p,names=read_file(tables/DEV[key]);n,d=p.shape;full=2**d-1
    ref=graph(p)
    rows=[]; subsets=dev_masks(p,key)
    for k in subsets:
        s=parts(k,d)
        dist=tv(aggregate(p,s)) if k!=full else ref.dist
        v=metrics(ref,dist);tree=tree_view(dist,ref)
        y=adaptive(tree,ref)
        q,_=quality(y,ref)
        rows.append(dict(mask=k,selected=codes(s),m=len(s),columns=len(s)+(k!=full),
                         dim=d-1 if k==full else len(s),**v,**q))
    save(out/'candidates.csv',rows)
    drops=[]
    for j in range(d):
        s=parts(full^(1<<j),d)
        dist=tv(p[:,s]);t=tree_view(dist,ref); y=adaptive(t,ref)
        q,_=quality(y,ref)
        drops.append(dict(removed=j+1,component=names[j],**metrics(ref,dist),**q))
    save(out/'single_drops.csv',drops)
    # Distribution of distances, degree and connected components.
    dis=[];edges=[];levels=[];iso=[]; cutoff=np.quantile(ref.radii,.5,method='inverted_cdf')
    nearest_d=ref.dense[np.arange(n),ref.near[:,0]]
    for name,v in [('all',ref.dist),('nearest',nearest_d),('tenth',ref.radii)]:
        dis.append(dict(quantity=name,**{f'q{x}':np.quantile(v,x/100,method='inverted_cdf') for x in (0,10,25,50,75,90,95,99,100)}))
    t=tree_view(ref.dist,ref)
    for tag,tau in [('abs2',.02),('abs3',.03),('abs5',.05),('abs7',.07),('abs10',.10),('median10',cutoff)]:
        deg=attach_edges(t,ref,tau)
        num,cc=connected_components(ref.dense<=tau+TOL,directed=False)
        counts_cc=np.bincount(cc)
        # One pair has an LCA at a single merge; accumulate all global cuts in chronological order.
        good=(t.size>1)&(t.f[:,0]>=.9-TOL)
        def frontier(v):return np.cumsum(v[n:]-v[t.left]-v[t.right])[::-1]
        c=frontier(good*t.size)/n;u=frontier(good*t.utility[:,0])/n
        singles=(n-np.cumsum((t.left<n).astype(int)+(t.right<n).astype(int)))[::-1]
        kk=np.arange(1,n)
        best=np.lexsort((kk,singles,-c.round(12),-u.round(12)))[0]+1
        cutlabels=cut_tree(t.tree,n_clusters=best).ravel()
        single=np.bincount(cutlabels)[cutlabels]==1
        height_labels=n-np.count_nonzero(t.tree[:,2]<=tau+TOL)
        y=adaptive(t,ref,tau=tau)
        q,_=quality(y,ref,tau);ab,_=quality(y,ref)
        edges.append(dict(scenario=tag,tau=tau,edges=deg.sum()//2,isolated=(deg==0).sum(),
                    median_degree=np.median(deg),q90_degree=np.quantile(deg,.9),components=num,largest=counts_cc.max(),
                    height_cut_k=height_labels,U_opt_k=best,U_opt_coverage=c[best-1],U_opt_singletons=single.sum(),
                    isolated_singletons=(single&(deg==0)).sum(),upper=min(1,np.floor((deg>0).sum()/np.sqrt(.9))/n),
                    adaptive_k=q['k'],adaptive_coverage=q['coverage'],absolute_coverage=ab['coverage']))
        if tag=='abs5':
            save(out/'singleton_diagnosis.csv',[dict(uik=i,valid=int(v),degree=int(g),singleton=bool(a),nearest=z)
                 for i,v,g,a,z in zip(f.uik,counts.sum(1),deg,single,nearest_d)])
            for lev in LEVELS+[best]:
                yy=cut_tree(t.tree,n_clusters=lev).ravel()
                q,detail=quality(yy,ref,detail=True)
                levels.append(dict(rule='global',level=lev,**q))
                for r in detail:iso.append(dict(rule='global',level=lev,**r))
            for cap in LEVELS:
                yy=adaptive(t,ref,cap);q,detail=quality(yy,ref,detail=True)
                levels.append(dict(rule='adaptive',level=cap,**q))
                for r in detail:iso.append(dict(rule='adaptive',level=cap,**r))
    save(out/'distances.csv',dis);save(out/'thresholds.csv',edges);save(out/'levels.csv',levels)
    save(out/'level_clusters.csv',iso)
    print(key,len(rows),'seconds',round(time.perf_counter()-start),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('key',choices=DEV);ap.add_argument('tables',type=Path)
    args=ap.parse_args();pilot(args.key,args.tables)
