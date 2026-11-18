"""Exact enumeration of mean losses and nested branch-and-bound feasibility."""
from itertools import combinations
from math import ceil,comb
from time import perf_counter
import argparse
from shared import *


def mean_optima(p):
    n,d=p.shape
    weights=(2*np.arange(1,n+1)-n-1)/(n*(n-1)/2)
    deviations=np.sort(p,axis=0).T@weights
    full=2**d-1
    means={}
    sums=[None]*(full+1)
    sums[0]=np.zeros(n)
    for omitted in range(1,full):
        bit=omitted & -omitted
        subtotal=sums[omitted-bit]+p[:,bit.bit_length()-1]
        sums[omitted]=subtotal
        if omitted.bit_count()>=2:
            means[full^omitted]=max(0,(deviations[list(parts(omitted,d))].sum()-np.dot(np.sort(subtotal),weights))/2)
    return means


def screen(p, baseline=None, primary_only=False):
    n,d=p.shape; full=2**d-1; tau=CFG['tau']
    a,b=np.triu_indices(n,1)
    signed=np.ascontiguousarray((p[a]-p[b]).T)
    pos=signed.clip(min=0); neg=(-signed).clip(min=0); del signed
    truth=distances(p,'TV'); close=np.count_nonzero(truth<=tau+TOL)
    means=mean_optima(p)
    by_size={m:min((s for s in means if s.bit_count()==m),
                   key=lambda s:(round(means[s],12),parts(s,d))) for m in range(1,d-1)}
    sources={full:{'full'}}
    for m,k in by_size.items():
        for method,s in filter_sets_cached(p,m).items():
            sources.setdefault(mask(s),set()).add(method)
        sources.setdefault(k,set()).add('mean')
    if baseline is not None:
        for m,k in baseline.items():sources.setdefault(k,set()).add('pilot_q95')
    if d==4:
        for k in means:sources.setdefault(k,set()).add('enumeration')
    order=np.argsort(-pos.mean(axis=1)-neg.mean(axis=1),kind='stable')
    qlimit=CFG['primary_q99'] if primary_only else max(CFG['q99_budgets'])
    rlimit=CFG['primary_risk'] if primary_only else max(CFG['risk_budgets'])
    cnt={'visited':0,'discarded':0,'envelope_masks':0}
    n_pairs=len(truth); rank99=ceil(.99*n_pairs); max_close=close/(1-rlimit)
    def visit(start,omitted,ps,ns):
        cnt['visited']+=1
        if omitted.bit_count()>=2:
            loss=np.minimum(ps,ns)
            if (np.count_nonzero(loss>qlimit+TOL)>n_pairs-rank99 or
                  (close and np.count_nonzero(truth-loss<=tau+TOL)>max_close+1e-8)):
                cnt['discarded']+=2**(d-start)-int(omitted.bit_count()+d-start==d)
                return
            if omitted!=full:
                sources.setdefault(full^omitted,set()).add('envelope')
                cnt['envelope_masks']+=1
        for t in range(start,d):
            j=int(order[t])
            if (omitted|(1<<j))!=full:visit(t+1,omitted|(1<<j),ps+pos[j],ns+neg[j])
    visit(0,0,np.zeros(n_pairs),np.zeros(n_pairs))
    assert cnt['discarded']+cnt['envelope_masks']==len(means),(cnt,len(means))
    del pos,neg,a,b
    return means,by_size,sources,cnt,truth


def filter_sets_cached(p,m):
    # Prefixes of one ranking; no repeated graph construction across sizes.
    return {k:tuple(sorted(r[:m])) for k,r in ranking(p).items()}


def ranking(p):
    if getattr(ranking,'last',None) is p:
        return ranking.value
    from scipy.spatial.distance import squareform
    near=exact_neighbours(p,10)
    edges=np.zeros((len(p),len(p)),bool)
    edges[np.arange(len(p))[:,None],near]=True
    a,b=np.where(np.triu(edges|edges.T,1))
    w=np.bincount(np.r_[a,b],minlength=len(p))
    den=(w[:,None]*(p-np.average(p,weights=w,axis=0))**2).sum(axis=0)
    rough=((p[a]-p[b])**2).sum(axis=0)
    lap=np.divide(rough,den,out=np.full_like(den,np.inf),where=den>0)
    value={'variance':np.argsort(-p.var(axis=0),kind='stable'),
           'laplacian':np.argsort(lap,kind='stable')}
    ranking.last,ranking.value=p,value
    return value


def characterize(p,truth,near,k,pooled=True,detail=True):
    d=p.shape[1]; s=parts(k,d)
    x=aggregate(p,s) if pooled else p[:,s]
    red=distances(x,'TV')
    loss=np.maximum(0,truth-red)
    q95,q99=np.quantile(loss,[.95,.99],method='inverted_cdf')
    row=dict(mask=k,selected=codes(s),m=len(s),repr='pool' if pooled else 'drop',
             columns=x.shape[1],dimension=d-1 if len(s)==d else len(s),mean=loss.mean(),
             q95=q95,q99=q99,maximum=loss.max(),local10=local_score(near,x))
    for t in CFG['taus'] if detail else [CFG['tau']]:
        count=np.count_nonzero(red<=t+TOL)
        false=np.count_nonzero((red<=t+TOL)&(truth>t+TOL))
        row[f'close_{int(round(100*t))}']=count
        row[f'false_{int(round(100*t))}']=false
        row[f'risk_{int(round(100*t))}']=false/count if count else np.nan
    return row,red


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tables',type=Path,required=True);args=ap.parse_args()
    for key,name in FILES.items():
        out=HERE/'results'/key;out.mkdir(parents=True,exist_ok=True)
        f,counts,p,names=read_file(args.tables/name); start=perf_counter()
        cert=pd.read_csv(PILOT/'results'/key/'all_pair_certificate.csv',dtype={'selected':str})
        baseline={int(r['size']):mask(tuple(int(t)-1 for t in r.selected.split())) for _,r in cert.iterrows()}
        means,best,sources,log,truth=screen(p,baseline)
        print(key,'screen',log,'materialize',len(sources),flush=True)
        near=exact_neighbours(p,CFG['local_h'])
        rows=[]; guarantees=[]; examples=[]
        a,b=np.triu_indices(len(p),1)
        for k,methods in sources.items():
            for pool in ([True,False] if methods & {'variance','laplacian'} else [True]):
                row,red=characterize(p,truth,near,k,pool)
                row['sources']='|'.join(sorted(methods if pool else methods & {'variance','laplacian'}))
                rows.append(row)
                if not pool: continue
                loss=np.maximum(0,truth-red)
                for eps_name,eps in [('0',0.),('0.5pp',.005),('1pp',.01),('2pp',.02),('Q95',row['q95']),('Q99',row['q99']),('max',row['maximum'])]:
                    t=CFG['tau']; central=red<=t-eps+TOL
                    joint=central & (loss<=eps+TOL)
                    guarantees.append(dict(mask=k,epsilon_type=eps_name,epsilon=eps,
                        true_close=int(np.sum(truth<=t+TOL)),accepted=int(central.sum()),
                        false_without_pair_bound=int(np.sum(central & (truth>t+2*TOL))),
                        certified_with_pair_bound=int(joint.sum()),false_certified=int(np.sum(joint&(truth>t+2*TOL)))))
                rest=parts((2**p.shape[1]-1)^k,p.shape[1])
                residual=p[:,rest].sum(axis=1) if rest else np.zeros(len(p))
                safe=red+np.minimum(residual[a],residual[b])<=CFG['tau']+TOL
                guarantees.append(dict(mask=k,epsilon_type='pair_mass',epsilon=np.nan,
                            true_close=int(np.sum(truth<=CFG['tau']+TOL)),accepted=int(safe.sum()),
                            false_without_pair_bound=int(np.sum(safe & (truth>CFG['tau']+2*TOL))),
                            certified_with_pair_bound=int(safe.sum()),false_certified=int(np.sum(safe&(truth>CFG['tau']+2*TOL)))))
        write(out/'geometry.csv',rows);write(out/'guarantee.csv',guarantees)
        write(out/'exact_mean_all_masks.csv',[dict(mask=k,m=k.bit_count(),mean=v) for k,v in means.items()])
        for t in CFG['taus']:
            i=int(np.argmin(abs(truth-(t-.001))))
            coord=[int(a[i]),int(b[i])]
            examples.append(dict(target=t,uik1=f.uik.iloc[coord[0]],uik2=f.uik.iloc[coord[1]],
                 counts1=json.dumps(counts[coord[0]].tolist()),counts2=json.dumps(counts[coord[1]].tolist()),
                 tv=truth[i],H=distances(p[coord],'H')[0]))
        write(out/'examples.csv',examples)
        log.update(n=len(p),pairs=len(truth),seconds=perf_counter()-start,input_sha256=digest(args.tables/name))
        (out/'screen.json').write_text(json.dumps(log,indent=2))
        print(key,'geometry complete',flush=True)

if __name__=='__main__': main()
