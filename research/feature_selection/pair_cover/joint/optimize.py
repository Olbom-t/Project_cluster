import numpy as np
from numba import njit

def initial(F,k,minimum,cap):
    n=len(F)
    radius=np.partition(F,minimum-1,axis=1)[:,minimum-1]
    near=np.full(n,np.inf)
    seeds=[]
    seed=int(radius.argmin())
    for _ in range(k):
        seeds.append(seed)
        near=np.minimum(near,F[seed])
        score=near-radius
        score[seeds]=-np.inf
        seed=int(score.argmax())
    D=F[:,seeds]
    order=np.argsort(D.T,kind='stable')
    y=np.full(n,-1,int)
    y[seeds]=np.arange(k)
    ptr=np.zeros(k,int)
    for _ in range(minimum-1):
        for g in range(k):
            while y[order[g,ptr[g]]]>=0:ptr[g]+=1
            y[order[g,ptr[g]]]=g
    sizes=np.bincount(y[y>=0],minlength=k)
    nearest=np.partition(D,1,axis=1)[:,:2]
    for i in np.argsort(-(nearest[:,1]-nearest[:,0]),kind='stable'):
        if y[i]>=0:continue
        g=np.argmin(np.where(sizes<cap,D[i],np.inf))
        y[i]=g
        sizes[g]+=1
    return y

@njit(cache=True)
def terms(s,b):
    e=40*b-s*(s-1)
    return (s if e<=0 else 0,-max(0,e),-b)

@njit(cache=True)
def sweep(A,y,c,s,b,order,minimum,cap):
    moves=0
    for i in order:
        g=y[i]
        if s[g]<=minimum:continue
        old=terms(s[g],b[g])
        new=terms(s[g]-1,b[g]-c[i,g])
        best=(0,0,0); dest=g
        for h in range(len(s)):
            if h==g or s[h]>=cap or c[i,h]*(s[g]-1)>c[i,g]*s[h]:continue
            was=terms(s[h],b[h]);now=terms(s[h]+1,b[h]+c[i,h])
            diff=(new[0]-old[0]+now[0]-was[0],new[1]-old[1]+now[1]-was[1],new[2]-old[2]+now[2]-was[2])
            if diff>best:best=diff;dest=h
        if dest!=g:
            b[g]-=c[i,g];b[dest]+=c[i,dest]
            s[g]-=1;s[dest]+=1;y[i]=dest
            for j in range(len(y)):
                if A[i,j]:
                    c[j,g]-=1;c[j,dest]+=1
            moves+=1
    return moves

def fit(F,k=64,minimum=21):
    n=len(F)
    if n<k*minimum or k<2:raise ValueError('Insufficient observations for configured group sizes')
    cap=2*int(np.ceil(n/k))
    y=initial(F,k,minimum,cap)
    A=F>.10
    c=np.column_stack([A[:,y==g].sum(1) for g in range(k)]).astype(np.int32)
    s=np.bincount(y)
    b=np.array([c[y==g,g].sum()//2 for g in range(k)])
    trace=[]
    for step in range(int(np.ceil(np.log2(n)))+1):
        good=40*b<=s*(s-1)
        trace.append(dict(step=step,covered=int(s[good].sum()),groups=int(good.sum()),bad_pairs=int(b.sum())))
        if step==int(np.ceil(np.log2(n))):break
        ratio=c[np.arange(n),y]/(s[y]-1)
        moves=sweep(A,y,c,s,b,np.argsort(-ratio,kind='stable'),minimum,cap)
        trace[-1]['moves']=moves
        if moves==0:break
    assert min(s)>=minimum and max(s)<=cap and np.array_equal(np.bincount(y),s)
    return y,trace
