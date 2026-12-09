"""Flat groups from robust pair-exceedance counts; no tree or initial labels."""
from math import isqrt, sqrt
from numba import njit
import numpy as np

TAU=.10
ALPHA=.05

@njit(cache=True)
def risk_edges(x,n,full_tv):
    size,d=x.shape
    B=np.zeros((size,size),np.bool_)
    for i in range(size):
        for j in range(i):
            dist=full_tv[i,j]
            bad=dist>TAU
            if not bad:
                pi=pj=ei=ej=0.
                for t in range(d):
                    a=x[i,t]*n[j];b=x[j,t]*n[i]
                    if a>b:
                        pi+=x[i,t]+.5;pj+=x[j,t]+.5
                    elif a==b:
                        ei+=x[i,t]+.5;ej+=x[j,t]+.5
                denom_i=n[i]+d*.5;denom_j=n[j]+d*.5
                v=0.
                for include_ties in (0,1):
                    u=(pi+include_ties*ei)/denom_i;w=(pj+include_ties*ej)/denom_j
                    v=max(v,u*(1-u)/n[i]+w*(1-w)/n[j])
                bad=dist+1.645*sqrt(v)>TAU
            B[i,j]=B[j,i]=bad
    return B

@njit(cache=True)
def prefix(order,B,minimum):
    last=0;bad=0;at_last=0
    for pos,i in enumerate(order):
        for t in range(pos):
            bad+=B[i,order[t]]
        m=pos+1
        if m>=minimum and 40*bad<=m*(m-1):
            last=m;at_last=bad
    return last,at_last

def rates(bad,sizes):
    return 2*bad/(sizes*(sizes-1))

def fit(counts,F, *, pair_scores=None, diagnostics=False):
    x=np.asarray(counts,dtype=np.int64)
    totals=x.sum(1)
    if np.any(x<0) or np.any(totals<=0) or len(x)<2 or F.shape!=(len(x),len(x)):
        raise ValueError('Expected positive vote totals and matching full TV')
    z=np.sqrt((x+.5)/(totals[:,None]+x.shape[1]/2))
    n=len(x); minimum=1+int(np.ceil(1/ALPHA))
    B=risk_edges(x,totals,F) if pair_scores is None else pair_scores
    A=F>TAU
    near=F<=TAU/2
    density=near.sum(1)
    free=np.arange(n)
    groups=[];seeds=[];robust=[];empirical=[]
    y=np.full(n,-1,int)
    while len(free)>=minimum and len(groups)<isqrt(n):
        seed=free[np.argmax(density[free])]
        order=free[np.argsort(((z[free]-z[seed])**2).sum(1),kind='stable')]
        m,b=prefix(order,B,minimum)
        if not m:break
        ix=order[:m]
        y[ix]=len(groups)
        groups.append(ix);seeds.append(int(seed));robust.append(b)
        empirical.append(A[np.ix_(ix,ix)].sum()//2)
        free=np.flatnonzero(y<0)
        if len(free):
            density[free]-=near[np.ix_(free,ix)].sum(1)
    if not groups:
        return np.zeros(n,int),dict(core_sizes=[],seeds=[],remainder=n)
    core_sizes=[len(ix) for ix in groups]
    sizes=np.array(core_sizes)
    robust=np.array(robust);empirical=np.array(empirical)
    if len(free):
        centers=np.stack([z[ix].mean(0) for ix in groups])
        D=((z[free,None,:]-centers[None,:,:])**2).sum(2)
        if len(groups)>1:
            best_two=np.partition(D,1,axis=1)[:,:2]
            priority=np.argsort(-(best_two[:,1]-best_two[:,0]),kind='stable')
        else:priority=np.arange(len(free))
        noisy=np.stack([B[np.ix_(free,ix)].sum(1) for ix in groups],axis=1)
        raw=np.stack([A[np.ix_(free,ix)].sum(1) for ix in groups],axis=1)
        for t,pos in enumerate(priority):
            obs=free[pos]
            now=rates(robust,sizes)
            added=rates(robust+noisy[pos],sizes+1)
            worst=np.maximum(added,now.max())
            top=now.argmax()
            worst[top]=max(added[top],np.max(np.delete(now,top),initial=0))
            before=40*empirical<=sizes*(sizes-1)
            after=40*(empirical+raw[pos])<=(sizes+1)*sizes
            coverage_delta=(sizes+1)*after-sizes*before
            g=np.lexsort((np.arange(len(groups)),D[pos],noisy[pos]/sizes,-coverage_delta,worst))[0]
            y[obs]=g
            robust[g]+=noisy[pos,g];empirical[g]+=raw[pos,g];sizes[g]+=1
            rest=priority[t+1:]
            noisy[rest,g]+=B[free[rest],obs]
            raw[rest,g]+=A[free[rest],obs]
    assert np.all(y>=0) and np.array_equal(np.bincount(y),sizes)
    info=dict(core_sizes=core_sizes,seeds=seeds,remainder=len(free))
    if diagnostics:
        info.update(initial_groups=groups,stop_seed=int(seed))
    return y,info
