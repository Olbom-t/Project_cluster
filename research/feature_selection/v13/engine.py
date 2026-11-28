"""Developmental selection by held-out multinomial risk and multiscale comparisons."""
import csv, io, json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist,cdist
from scipy.stats import t
from sklearn.metrics import adjusted_rand_score as ari

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
CFG=json.loads((ROOT/'protocol.json').read_text())
KS=CFG['structure_k']; SCALES=CFG['comparison_k']
def load(i):
    if i>12:
        f=pd.read_csv(BASE/f'EV1_receipt2/normalized/{i}.csv')
        return f.iloc[:,:2],f.iloc[:,2:].to_numpy(),[k.removeprefix('votes | ') for k in f.columns[2:]]
    f=pd.read_csv(BASE/f'v12/results/labels/{i:02}.csv').iloc[:,:2]
    inv=pd.read_csv(BASE/'inventory.csv').iloc[i-1]
    with ZipFile(BASE/'source_csv.zip') as z: h,*rows=csv.reader(io.StringIO(z.read(inv.source).decode('cp1251')),delimiter=';')
    j=h.index('uik')+13; names=h[j:j+inv.parts]; selection=[rows[k-2] for k in f.source_line]
    assert all(r[j-13]==u for r,u in zip(selection,f.uik))
    return f,np.array([r[j:j+inv.parts] for r in selection],int),names
def draw(c,seed,model):
    rng=np.random.default_rng(seed);n=c.sum(1);h=np.maximum(1,np.rint(.95*n).astype(int))
    if model=='H':return np.stack([rng.multivariate_hypergeometric(x,int(m)) for x,m in zip(c,h)])
    return np.stack([rng.multinomial(int(m),x/N) for x,N,m in zip(c,n,h)])
def shares(c):return c/c.sum(1,keepdims=True)
def project(p,blocks):return np.column_stack([p[:,g].sum(1) for g in blocks])
def full(d):return tuple((j,) for j in range(d))
def code(s):return '.'.join(str(sum(1<<j for j in g)) for g in s)
def weights(mu,g):
    w=mu[list(g)];return w/w.sum() if w.sum() else np.full(len(g),1/len(g))
def lossrows(p,n,g,w):
    x=p[:,g];s=x.sum(1);dot=x@w
    bias=((x-s[:,None]*w)**2).sum(1)
    correction=2*((1-s)*dot-s+(x*x).sum(1))/np.maximum(1,n-1)
    return bias+correction
def bound(v,upper=True,alpha=.05):
    v=np.asarray(v);return v.mean()+(1 if upper else -1)*t.ppf(1-alpha,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else (np.inf if upper else -np.inf)
def search(c):
    p=shares(c);n=c.sum(1);perm=np.random.default_rng(130031).permutation(len(c));tr,va=np.array_split(perm,2)
    tr=tr[n[tr]>1];va=va[n[va]>1];d=c.shape[1];s=full(d)
    if min(len(tr),len(va))<2:return s,np.inf,[],[]
    mu=p[tr].mean(0);cache={g:0. for g in s};hist=[];effects=[]
    while len(s)>2:
        opts=[]
        for j,g in enumerate(s):
            for h in s[j+1:]:
                u=tuple(sorted(g+h))
                if u not in cache:cache[u]=lossrows(p[tr],n[tr],u,weights(mu,u)).mean()
                delta=cache[u]-cache[g]-cache[h]
                opts.append((delta,u,g,h))
                if len(s)==d:effects.append((code((u,)),delta))
        delta,u,g,h=min(opts)
        if delta>=0:break
        s=tuple(sorted([v for v in s if v not in (g,h)]+[u]));hist.append((code(s),delta))
    if s==full(d):return s,0.,hist,effects
    v=sum(lossrows(p[va],n[va],g,weights(mu,g)) for g in s if len(g)>1)
    return s,bound(v),hist,effects

def tree(p,ks=KS):
    # Binary splits along the coordinate with greatest within-node sum of squares.
    nodes={0:np.arange(len(p))};pending={};out={}
    def candidate(ix):
        x=p[ix];v=x.var(0);j=int(np.argmax(v))
        if len(ix)<2 or v[j]<=1e-24:return None
        order=np.argsort(x[:,j],kind='stable');v=x[order,j];r=np.arange(1,len(v))
        gain=(np.cumsum(v)[:-1]-r*v.mean())**2*len(v)/(r*(len(v)-r));gain[np.diff(v)<=1e-14]=-1
        a=int(np.argmax(gain))
        if gain[a]<=0:return None
        return float(gain[a]),ix[order[:a+1]],ix[order[a+1:]]
    pending[0]=candidate(nodes[0])
    for k in range(2,max(ks)+1):
        avail=[i for i,x in pending.items() if x is not None]
        if avail:
            g=max(avail,key=lambda i:(pending[i][0],-i));_,a,b=pending.pop(g)
            nodes[g]=a;nodes[k-1]=b;pending[g]=candidate(a);pending[k-1]=candidate(b)
        if k in ks:
            y=np.zeros(len(p),int)
            for u,ix in nodes.items():y[ix]=u
            out[k]=y
    return out
def prototypes(p,y):
    return np.vstack([p[y==j].mean(0) for j in np.unique(y)])
def profile(p,y):
    dist=cdist(p,prototypes(p,y),'cityblock')*.5
    own=dist[np.arange(len(p)),y].copy();dist[np.arange(len(p)),y]=np.inf
    return own,dist.min(1)-own
def choose(p,labels):
    rows=[]
    for k,y in labels.items():
        centers=prototypes(p,y)
        own=.5*np.abs(p-centers[y]).sum(1)
        size=np.bincount(y); pairs=size*(size-1)//2
        r={}
        for level in (.10,.15,.20):
            close=np.bincount(y[own<=level/2+1e-14],minlength=len(size))
            ok=(pairs>0)&(close*(close-1)//2>=1+np.ceil(.95*(pairs-1)))
            r[level]=size[ok].sum()/len(y)
        rows.append((k,r))
    for level in (.1,.15,.2):
        for k,r in rows:
            if r[level]>=.9:return k
    return max(rows,key=lambda z:(z[1][.20],-z[0]))[0]
def distort(p,s):
    # Evaluate exact pairwise loss in strips, bounding peak memory.
    q=project(p,s);bad=0;mx=0.;N=len(p)*(len(p)-1)//2
    for lo in range(0,len(p),96):
        hi=min(lo+96,len(p));end=len(p)
        a=cdist(p[lo:hi],p[lo:],'cityblock');a-=cdist(q[lo:hi],q[lo:],'cityblock')
        for j in range(hi-lo):
            v=a[j,j+1:]*.5
            if v.size:bad+=np.sum(v>.02+1e-12);mx=max(mx,float(v.max()))
    return bad/N,mx
def run(c):
    p=shares(c);base=full(c.shape[1]);s,hi,path,pairs=search(c)
    by=tree(p);bk=choose(p,by);info=dict(candidate=code(s),base_k=bk,risk_upper=hi)
    shape=[];stability=[];fail=[]
    if s!=base:
        cy=tree(project(p,s));ck=choose(p,cy);info['candidate_k']=ck
        bad,mx=distort(p,s);info.update(pair_tail=bad,max_loss=mx)
        if hi>=0:fail.append('risk')
        if bad>.01:fail.append('TV99')
        for k in SCALES:
            b,g=profile(p,by[k]);a,h=profile(p,cy[k])
            u=bound(a-b);l=bound(h-g,False)
            shape.append(dict(k=k,radius_delta=(a-b).mean(),radius_upper=u,gap_delta=(h-g).mean(),gap_lower=l))
            if u>.01 or l<-.02:fail.append(f'shape{k}')
        # Include adaptive configuration as a third paired comparison.
        if not fail:
            for m in ('H','M'):
                diff=[]
                for j in range(CFG['inner_R']):
                    x=shares(draw(c,130400+100*j+(m=='M'),m))
                    by1=tree(x);cy1=tree(project(x,s))
                    cfg_b=choose(x,by1);cfg_c=choose(x,cy1)
                    diff.append([ari(cy[k],cy1[k])-ari(by[k],by1[k]) for k in SCALES]+[ari(cy[ck],cy1[cfg_c])-ari(by[bk],by1[cfg_b])])
                for name,v in zip(['3','20','adaptive'],np.array(diff).T):
                    lower=bound(v,False)
                    stability.append(dict(model=m,scale=name,delta=v.mean(),lower=lower))
                    if lower<-.02:fail.append('ARI'+m+name)
        if not fail:final,k,y=s,ck,cy[ck]
        else:final,k,y=base,bk,by[bk]
    else:final,k,y=base,bk,by[bk];fail=['no_merge']
    info.update(selected=code(final),k=k,dim=len(final)-1,reasons='|'.join(fail) or 'accepted')
    return info,y,by,shape,stability,path,pairs
