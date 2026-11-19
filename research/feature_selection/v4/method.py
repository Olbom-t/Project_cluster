"""Partial clustering of full precinct arrays with an explicit certificate for each group."""
from pathlib import Path
import sys
import numpy as np
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'pilot3'))
from study import tv, parts, aggregate, read_file, nearest, TOL, save
from transfer import bank


def groups(y):
    return [np.flatnonzero(y==c) for c in np.unique(y[y>=0])]


def distinct_unknown(y):
    z=y.copy()
    z[z<0]=np.arange((z<0).sum())+len(z)
    return z


def ari(y,z):
    return adjusted_rand_score(distinct_unknown(y),distinct_unknown(z))


def overlap(y,z):
    matches=[]
    for ix in groups(y):
        vals,counts=np.unique(z[ix],return_counts=True)
        best=max((c/(len(ix)+np.sum(z==v)-c) for v,c in zip(vals,counts) if v>=0),default=0.)
        matches.append(best)
    return np.array(matches)


def restrict(y,m,limit=None):
    gs=sorted(groups(y),key=lambda ix:(-len(ix),ix[0]))
    kept=[ix for ix in gs if len(ix)>=m][:limit]
    result=np.full(len(y),-1,int)
    for i,ix in enumerate(kept):result[ix]=i
    return result


class Array:
    def __init__(self,p,tau=.05):
        self.p=p; self.n,self.d=p.shape
        self.full=(1<<self.d)-1
        self.tau=tau; self.v=tv(p); self.mat=squareform(self.v)
        self.edge=self.mat<=tau+TOL
        self.degree=self.edge.sum(1)-1
        self.true=int((self.v<=tau+TOL).sum())
        self.near=None

    def distances(self,k):
        return self.v if k==self.full else tv(aggregate(self.p,parts(k,self.d)))

    def geo(self,red,detail=False):
        loss=np.maximum(0,self.v-red)
        close=red<=self.tau+TOL;called=int(close.sum())
        risk=1-self.true/called if called else np.nan
        if not detail and (not np.isfinite(risk) or risk>.1+TOL or
                np.sum(loss>.01+TOL)>len(loss)-int(np.ceil(.99*len(loss)))):
            return None
        if self.near is None:self.near,self.radius=nearest(self.mat,min(10,self.n-1))
        ids,_=nearest(squareform(red),min(10,self.n-1))
        spatial=np.mean(self.mat[np.arange(self.n)[:,None],ids]<=self.radius[:,None]+.001+TOL)
        return dict(mean=loss.mean(),q95=np.quantile(loss,.95,method='inverted_cdf'),
                    q99=np.quantile(loss,.99,method='inverted_cdf'),maximum=loss.max(),risk=risk,local=spatial)

    def partition(self,k,algorithm,m,red=None):
        if red is None:red=self.distances(k)
        if algorithm=='tree':
            t=linkage(red,method='complete');order=t.copy()
            order[:,2]=np.arange(self.n-1)
            ancestor=cophenet(order).astype(np.int32)
            count=np.r_[np.zeros(self.n),np.bincount(ancestor[self.v<=self.tau+TOL],minlength=self.n-1)]
            children=t[:,:2].astype(int)
            for i,(a,b) in enumerate(children,self.n):count[i]+=count[a]+count[b]
            result=np.full(self.n,-1,int);stack=[2*self.n-2];number=0
            while stack:
                j=stack.pop()
                if j<self.n:continue
                size=int(t[j-self.n,3])
                if size<m:continue
                if count[j]+TOL>=.9*size*(size-1)/2:
                    branch=[j]
                    while branch:
                        node=branch.pop()
                        if node<self.n:result[node]=number
                        else:branch.extend(children[node-self.n])
                    number+=1
                else:stack.extend(children[j-self.n])
            return restrict(result,m)
        if algorithm!='graph':raise ValueError(algorithm)
        mat=self.mat if k==self.full else squareform(red)
        # First seed: most original neighbours. Candidates are taken in model-distance order.
        available=np.ones(self.n,bool);result=np.full(self.n,-1,int);number=0
        for seed in np.argsort(-self.degree,kind='stable'):
            if not available[seed]:continue
            possible=np.flatnonzero(self.edge[seed]&available)
            if len(possible)<2:continue
            cand=possible[possible!=seed]
            cand=cand[np.argsort(mat[seed,cand].round(12),kind='stable')]
            accepted=[seed];links=np.ones(len(cand),int)
            for j,node in enumerate(cand):
                if 10*links[j]>=9*len(accepted):
                    accepted.append(node)
                    links[j+1:]+=self.edge[node,cand[j+1:]]
            if len(accepted)>=2:
                result[accepted]=number;available[accepted]=False;number+=1
        return restrict(result,m)

    def stats(self,y,detail=False):
        rows=[]; hits=0;pairs=0;bad=0;sizes=[]
        for cl,ix in enumerate(groups(y)):
            size=len(ix);sizes.append(size)
            denominator=size*(size-1)//2
            h=(int(self.edge[np.ix_(ix,ix)].sum())-size)//2
            hits+=h;pairs+=denominator
            f=h/denominator;bad+=size*(f<.9-TOL)
            row=dict(cluster=int(y[ix[0]]),n=size,F=f)
            if detail:
                a,b=np.triu_indices(size,1);d=self.mat[ix[a],ix[b]]
                q=np.quantile(d,[.5,.9,.95],method='inverted_cdf')
                row.update(mean=d.mean(),median=q[0],q90=q[1],q95=q[2],maximum=d.max())
            rows.append(row)
        return dict(k=len(rows),covered=sum(sizes),coverage=sum(sizes)/self.n,bad=bad,
                    bad_fraction=bad/self.n,good_coverage=(sum(sizes)-bad)/self.n,
                    largest=max(sizes,default=0),largest_fraction=max(sizes,default=0)/self.n,
                    unassigned=int((y<0).sum()),singletons=sizes.count(1),pairs=pairs,
                    F=hits/pairs if pairs else np.nan,worst=min((r['F'] for r in rows),default=np.nan)),rows


def sample(counts,seed,fraction=.95):
    n=np.maximum(1,np.rint(counts.sum(1)*fraction).astype(int))
    rng=np.random.default_rng(seed)
    c=np.array([rng.multivariate_hypergeometric(row,int(s)) for row,s in zip(counts,n)])
    return c,c/n[:,None]


def margin(b,absolute=.01,relative=.05):
    return min(absolute,relative*b)


def sufficient(v,b):
    return (v['k']>0 and b['k']>0 and all(v[c]>=b[c]-margin(b[c])-TOL for c in ('coverage','F','worst')))


def nominate(g,alg,m):
    base=g.partition(g.full,alg,m);b,_=g.stats(base)
    options={g.full:base};eligible=[]
    for k in bank(g.p):
        red=g.distances(k);met=g.geo(red)
        if met is None:
            if g.d!=4:break
            continue
        y=g.partition(k,alg,m,red);options[k]=y
        val,_=g.stats(y)
        if sufficient(val,b):
            eligible.append((k.bit_count(),-val['coverage'],-met['local'],met['mean'],k))
    return [row[-1] for row in sorted(eligible)],options


def paired_lower(delta):
    x=np.asarray(delta);rng=np.random.default_rng(4317)
    return np.quantile(x[rng.integers(len(x),size=(2000,len(x)))].mean(axis=1),.05)


def confirm(counts,g,alg,m,seed,inner,candidate,ys):
    deltas=[]
    for j in range(inner):
        _,q=sample(counts,seed+j);trial=Array(q,g.tau)
        pair=[]
        for k in [candidate,g.full]:
            y=trial.partition(k,alg,m);v,_=trial.stats(y)
            unchanged,_=g.stats(y)
            pair.append((ari(ys[k],y),v,unchanged))
        (a,v,o),(ar,b,bo)=pair
        row=[a-ar+.02]
        for va,ba in [(v,b),(o,bo)]:
            for key in ('good_coverage','F','worst'):
                # No reported pair provides no affirmative evidence of non-inferiority.
                row.append(va[key]-ba[key]+margin(ba[key]))
        deltas.append(row)
    bounds=np.array([paired_lower(col) for col in np.array(deltas).T])
    accepted=np.all(np.isfinite(bounds)&(bounds>=-TOL))
    return bool(accepted),bounds.tolist()


def decide(counts,g,alg,m,seed,inner=16):
    ranked,ys=nominate(g,alg,m); bounds={}
    for k in ranked:
        ok,bounds[k]=confirm(counts,g,alg,m,seed,inner,k,ys)
        if ok:return k,ranked[0],ys,bounds
    return g.full,(ranked[0] if ranked else g.full),ys,bounds
