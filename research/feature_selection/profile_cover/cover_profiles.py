"""Partial set cover and all-precinct safety radius in full TV."""
import numpy as np
from math import ceil

def path(B, target, centers=()):
    chosen=list(centers)
    free=~B[chosen].any(0) if chosen else np.ones(len(B),bool)
    gain=B[:,free].sum(1)
    steps=[]
    while len(B)-free.sum()<target:
        j=int(np.argmax(gain))
        new=B[j]&free
        before=len(B)-int(free.sum())
        assert gain[j]==new.sum()>0
        steps.append((j,before,int(gain[j])))
        chosen.append(j)
        gain-=B[new].sum(0)
        free[new]=False
    return chosen,steps

def packing(F,r):
    order=np.argsort((F<=2*r).sum(1),kind='stable')
    available=np.ones(len(F),bool);size=0
    for i in order:
        if available[i]:
            size+=1;available[F[i]<=2*r]=False
    return size

def frontier(F,r):
    B=F<=r
    centers,steps=path(B,len(F))
    ball_sums=np.cumsum(np.sort(B.sum(1))[::-1])
    pack=packing(F,r)
    curve=[dict(radius=r,k=k,center=i,covered=b+g,max_gain=g) for k,(i,b,g) in enumerate(steps,1)]
    bounds=[]
    for c in [.90,.95,1.]:
        T=ceil(c*len(F))
        lower=max(int(np.searchsorted(ball_sums,T))+1,pack-(len(F)-T),
                  max(ceil((T-b)/g) for _,b,g in steps if b<T))
        upper=next(row['k'] for row in curve if row['covered']>=T)
        assert lower<=upper
        bounds.append(dict(radius=r,target=c,lower=lower,upper=upper,packing=pack))
    return curve,bounds,centers[:bounds[0]['upper']]

def fit(F,r=.05,c=.90,inner=None):
    n=len(F); T=ceil(c*n)
    B=F<=r; outer=F<=2*r
    if inner is None:inner,_=path(B,T)
    centers,_=path(outer,n,inner)
    a=B[centers].sum(0);b=outer[centers].sum(0)
    keep=[]
    for j in reversed(centers):
        if np.all(b>outer[j].astype(int)) and np.count_nonzero(a>B[j].astype(int))>=T:
            a-=B[j];b-=outer[j]
        else:keep.append(j)
    centers=np.array(keep[::-1])
    D=F[:,centers]; y=D.argmin(1)
    idx=np.arange(n);error=D[idx,y].copy()
    D[idx,y]=np.inf
    rival=D.argmin(1)
    gap=D[idx,rival]-error
    assert (error<=r).sum()>=T and error.max()<=2*r and np.array_equal(y[centers],np.arange(len(centers)))
    return centers,y,error,rival,gap
