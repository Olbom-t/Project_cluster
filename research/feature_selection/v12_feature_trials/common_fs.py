from pathlib import Path
from functools import lru_cache
import csv,io,json,time,sys
from itertools import combinations
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
sys.path.insert(0,str(BASE/'v12'))
import features12 as feat,study
from structure12 import old,evaluate,setting,key,grids
from sklearn.metrics import adjusted_rand_score

OUTPUT=ROOT/'results'
def write(f,rows):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(f,index=False)
def real_dir(i):return BASE/('v12/results' if i<=12 else 'EV1_receipt2/runs')
def sample(sc,j):
    rng=np.random.default_rng(2911410+1000*sc+j);n=144;d=5
    z0=rng.choice(3,n,p=[.55,.33,.12]);z=z0.copy()
    N=rng.integers(18,90,n) if sc==0 else rng.integers(150,1200,n)
    m=np.array([[.60,.18,.12,.10],[.20,.53,.17,.10],[.16,.24,.50,.10]])[z]
    p=np.c_[m[:,:3],m[:,3]*.4,m[:,3]*.6]
    if sc==0: # two physically identical counts per pair (exact TV isometry)
        counts=np.stack([rng.multinomial(a,b) for a,b in zip(N,m)])
        c=np.c_[2*counts[:,:3],counts[:,3],counts[:,3]];p=np.c_[m[:,:3],m[:,3]/2,m[:,3]/2]
        return c,p,z
    if sc==1: # small drift in a proportional block
        v=rng.uniform(-.003,.003,n);p[:,3]+=v;p[:,4]-=v
    if sc==2: # low mass, small ballots and no group information in the split
        p[:,:3]*=.98/.90;p[:,3:]=[.01,.01];N=rng.integers(60,180,n)
    if sc==3: # weak split within each of three families
        b=rng.integers(2,size=n);z=z*2+b
        p[:,3]+=(2*b-1)*.017;p[:,4]-=(2*b-1)*.017
    if sc==4: # rare within-family type
        b=rng.random(n)<.06;z=z*2+b;p[b,3]+=.043;p[b,4]-=.043
    if sc==5: # crossed contrasts on independent axes identify four cells jointly
        u=rng.integers(2,size=n);v=rng.integers(2,size=n);z=2*u+v
        p=np.tile([.25,.25,.2,.2,.1],(n,1));p[:,0]+=(2*u-1)*.11;p[:,1]-=(2*u-1)*.11
        p[:,2]+=(2*v-1)*.11;p[:,3]-=(2*v-1)*.11
    if sc==6:
        z=None;u=rng.random(n);p=np.array([.41,.19,.13,.14,.13])+u[:,None]*[-.20,.12,.10,-.08,.06]
    if sc==7:
        z=rng.choice(2,n,p=[.85,.15]);p=np.array([[.65,.26,.06,.018,.012],[.20,.65,.12,.018,.012]])[z];N=rng.integers(500,1500,n)
    return np.stack([rng.multinomial(a,b) for a,b in zip(N,p)]),p,z
def load(i):
    if i>=100:
        c,p,z=sample((i-100)//6,(i-100)%6)
        return pd.DataFrame({'source_line':np.arange(len(c))+2,'uik':np.arange(len(c))+1}),c,[f'x{k+1}' for k in range(c.shape[1])],p,z
    if i>12:
        f=pd.read_csv(BASE/f'EV1_receipt2/normalized/{i}.csv')
        return f.iloc[:,:2],f.iloc[:,2:].to_numpy(),[k.removeprefix('votes | ') for k in f.columns[2:]],None,None
    f=pd.read_csv(real_dir(i)/f'labels/{i:02}.csv').iloc[:,:2];r=pd.read_csv(BASE/'inventory.csv').iloc[i-1]
    with ZipFile(BASE/'source_csv.zip') as z:h,*rows=csv.reader(io.StringIO(z.read(r.source).decode('cp1251')),delimiter=';')
    pos=h.index('uik')+13;rr=[rows[q-2] for q in f.source_line];assert list(f.uik)==[v[pos-13] for v in rr]
    return f,np.array([v[pos:pos+r.parts] for v in rr],int),h[pos:pos+r.parts],None,None
def extra(c):
    d=c.shape[1];small=sorted(np.argsort((c/c.sum(1,keepdims=True)).mean(0),kind='stable')[:4])
    atoms=set(old.atom(d));out={}
    for a,b in combinations(small,2):
        e,g=1<<int(a),1<<int(b);others=atoms-{e,g}
        out[tuple(sorted(others|{e+g}))]='merge_pair'
        out[tuple(sorted(others))]='omit_pair'
        u,v=[1<<int(z) for z in small if z not in (a,b)]
        out[tuple(sorted((others-{u,v})|{e+g,u+v}))]='two_merges'
    return out
def pilot_rows(c,ref,bank):
    a=c[old.panel(len(c),384)]
    base=next(r for r in grids(c,old.atom(c.shape[1]))[0] if key(r)==key(ref));rows=[]
    for s in sorted(bank):
        grid,_=grids(c,s)
        for arm,r in enumerate([next(v for v in grid if key(v)==key(ref)),setting(grid)[0]]):
            v=sum([r['q']>base['q']+old.v.eps(base['q']),r['c10']<base['c10']-.02,r['sil']<base['sil']-.02,r['H']<base['H']-.02,r['M']<base['M']-.02])
            rows.append(dict(s=s,arm=arm,viol=v,dim=old.coords(s,c.shape[1]),loss=old.losses(a,s)['loss99'],H=r['H'],M=r['M'],c10=r['c10']))
    return rows
def legacy_rank(rows):
    winners=set()
    for arm in (0,1):
        r=[z for z in rows if z['arm']==arm]
        for secondary in (lambda z:z['dim'],lambda z:-min(z['H'],z['M'])):
            winners.add(min(r,key=lambda z:(z['viol'],secondary(z),z['loss'],z['s']))['s'])
    return sorted(winners)
def risks(c,bank):
    p=c/c.sum(1,keepdims=True);N=c.sum(1);tr,va=np.array_split(np.random.default_rng(240031).permutation(len(c)),2);va=va[N[va]>1]
    mu=p[tr].mean(0);v=p[va];n=N[va]-1;d=c.shape[1];memo={}
    def block(mask):
        if mask not in memo:
            ix=[j for j in range(d) if mask>>j&1];x=v[:,ix];mass=x.sum(1)
            a=mu[ix];w=a/a.sum() if a.sum() else np.ones(len(ix))/len(ix)
            dot=x@w
            memo[mask]=((x-mass[:,None]*w)**2).sum(1)+2*((1-mass)*dot-mass+(x*x).sum(1))/n
        return memo[mask]
    out={}
    for s in bank:
        omitted=(1<<d)-1-sum(s);groups=list(s)+([omitted] if omitted else [])
        vals=sum((block(mask) for mask in groups if mask.bit_count()>1),start=np.zeros(len(va)))
        out[s]=(vals.mean(),vals.std(ddof=1)/np.sqrt(len(vals)))
    return out
def storage(i,arm):return OUTPUT/arm
def read(folder,i,arm):return pd.read_csv(storage(i,arm)/folder/f'{i:02}.csv',dtype={'s':str})
IDS=list(range(1,21))+list(range(100,148))
