from pathlib import Path
import sys
import numpy as np
from numba import njit
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'type_definition'))
from td1_runs import old
from metrics10 import CRIT
from scipy.stats import t

# Local merges introduce intermediate k outside the archived search grid.
for count in range(2,81):
    if count not in CRIT:
        CRIT[count]=t.ppf(1-.05/count,7)

@njit(cache=True)
def averages(D,y,size):
    sums=np.zeros((len(y),len(size)))
    for i in range(len(y)):
        for j in range(len(y)):
            sums[i,y[j]]+=D[i,j]
    for i in range(len(y)):
        for g in range(len(size)):
            sums[i,g]/=max(1,size[g]-(y[i]==g))
    return sums

def canonical(y):
    return np.unique(y,return_inverse=True)[1]

def measures(F,sorted_pairs,y):
    k=int(y.max()+1)
    g=old.geometry(sorted_pairs,y,k,True)
    arr=g.pop('groups')
    g.update(k=k,sil=old.silhouette(F,y,k),groups=arr)
    return g

def score(g):
    return (-int(np.floor((g['c10']+1e-12)/.02)),g['q'],-g['c10'],g['worst'],g['k'])

def shape(g,b):
    return (g['q']<=b['q']+old.v.eps(b['q'])+1e-12 and
        g['c10']>=b['c10']-.02-1e-12 and g['sil']>=b['sil']-.02-1e-12 and
        all(g[key]<=b[key]+old.v.eps(b[key])+1e-12 for key in ('worst','bigq') if np.isfinite(b[key])))

def ancestry(y,z,base,trial):
    ct=np.bincount(y*(z.max()+1)+z,minlength=(y.max()+1)*(z.max()+1)).reshape(y.max()+1,-1)
    parent=ct.argmax(axis=0)
    for h,v in enumerate(parent):
        original=base['groups'][v,1];current=trial['groups'][h,1]
        if np.isfinite(current) and (not np.isfinite(original) or current>original+old.v.eps(original)+1e-12):return False
    return True

def proposals(W,y,quality,limit):
    k=y.max()+1;ix=np.arange(len(y));size=np.bincount(y)
    av=averages(W,y,size);own=av[ix,y].copy()
    av[ix,y]=np.inf
    av[:,size<12]=np.inf
    target=av.argmin(1)
    gain=own-av[ix,target]
    queue=np.argsort(-gain,kind='stable')
    queue=[i for i in queue if size[y[i]]>12 and np.isfinite(gain[i])]
    if queue:
        z=y.copy();i=queue[0];z[i]=target[i];yield 'move',z
        z=y.copy();rem=size.copy();moved=0
        for i in queue:
            if gain[i]<=0 or moved>=max(2,len(y)//25):break
            if rem[y[i]]<=12:continue
            rem[y[i]]-=1;z[i]=target[i];moved+=1
        if moved>1:yield 'moves',z
    # Best mutual exchange, including groups of exactly twelve.
    order=np.argsort(-gain,kind='stable');best={}
    for i in order:
        if np.isfinite(gain[i]) and size[y[i]]>=12:best.setdefault((y[i],target[i]),i)
    swaps=[(gain[i]+gain[best[b,a]],i,best[b,a]) for (a,b),i in best.items() if a<b and (b,a) in best]
    if swaps:
        _,i,j=max(swaps);z=y.copy();z[i],z[j]=y[j],y[i];yield 'swap',z
    centers=np.array([group[np.argmin(own[group])] for h in range(k) for group in [ix[y==h]]])
    between=W[np.ix_(centers,centers)]
    pairs=sorted((between[a,b],a,b) for a in range(k) for b in range(a+1,k) if size[a]+size[b]>=12)
    if pairs and k>2:
        _,a,b=pairs[0];z=y.copy();z[y==b]=a;yield 'merge',canonical(z)
    splittable=[h for h in range(k) if size[h]>=24]
    if not splittable:return
    h=max(splittable,key=lambda h:(quality['groups'][h,1],size[h],-h))
    members=ix[y==h];center=centers[h]
    a=members[W[center,members].argmax()];b=members[W[a,members].argmax()]
    if W[a,b]==0:return
    diff=W[members,a]-W[members,b]
    cut=int(np.clip(np.sum(diff<=0),12,len(members)-12))
    right=members[np.lexsort((members,diff))[cut:]]
    z=y.copy();z[right]=k
    if k<limit:yield 'split',z.copy()
    others=[pair for pair in pairs if h not in pair[1:]]
    if others:
        _,a,b=others[0];z[y==b]=a;yield 'split_merge',canonical(z)

def improve(F,W,sorted_pairs,y,g=None):
    original=y.copy()
    base=measures(F,sorted_pairs,y) if g is None else g
    current=base
    path=[];tried={}
    for _ in range(3):
        best=current;chosen=None
        seen=set()
        for op,z in proposals(W,y,current,base['k']):
            if z.tobytes() in seen:continue
            seen.add(z.tobytes());tried[op]=tried.get(op,0)+1
            r=measures(F,sorted_pairs,z)
            if score(r)<score(best) and shape(r,base) and ancestry(original,z,base,r):
                best=r;chosen=(op,z)
        if chosen is None:break
        op,y=chosen;path.append(op);current=best
    return y,current,'/'.join(path),tried
