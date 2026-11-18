"""All global complete-linkage cuts using additive full-space graph statistics."""
from scipy.cluster.hierarchy import linkage, cophenet, cut_tree
from scipy.spatial.distance import squareform
from shared import *


class PairGraph:
    def __init__(self,p):
        self.n=len(p)
        self.dist=distances(p,'TV')
        self.dense=squareform(self.dist)
        a,b=np.triu_indices(self.n,1)
        self.edges=[]
        for tau in CFG['taus']:
            ix=np.flatnonzero(self.dist<=tau+TOL)
            degree=np.bincount(a[ix],minlength=self.n)+np.bincount(b[ix],minlength=self.n)
            self.edges.append((ix,1/degree[a[ix]]+1/degree[b[ix]]))


class Cuts:
    def __init__(self,graph,x,method='complete',primary_only=False):
        n=self.n=graph.n
        self.tree=linkage(distances(x,'TV'),method=method)
        left,right=self.tree[:,:2].astype(int).T
        self.left,self.right=left,right
        self.size=np.r_[np.ones(n,dtype=int),self.tree[:,3].astype(int)]
        # Chronological heights turn cophenetic distances into LCA merge indices even at ties.
        ids=self.tree.copy();ids[:,2]=np.arange(n-1,dtype=float)
        lca=cophenet(ids).astype(np.int32)
        pairs=np.zeros((2*n-1,len(graph.edges)),dtype=np.int64)
        util=np.zeros_like(pairs,dtype=float)
        for h,(idx,weight) in enumerate(graph.edges):
            if primary_only and h!=2: continue
            node=lca[idx]
            pairs[n:,h]=np.bincount(node,minlength=n-1)
            util[n:,h]=np.bincount(node,weights=weight,minlength=n-1)
        for t,(u,v) in enumerate(zip(left,right)):
            pairs[n+t]+=pairs[u]+pairs[v]
            util[n+t]+=util[u]+util[v]
        denom=self.size*(self.size-1)//2
        self.f=np.divide(pairs,denom[:,None],out=np.zeros_like(util),where=denom[:,None]>0)
        self.utility=util
        self.singletons=(n-np.cumsum((left<n).astype(int)+(right<n).astype(int)))[::-1]
        self._labels={}

    def sum_frontier(self,value):
        # Ordered by increasing k=1..n-1, after each merge.
        return np.cumsum(value[self.n:]-value[self.left]-value[self.right])[::-1]

    def curve(self,t,a):
        good=(self.size>1)&(self.f[:,t]>=a-TOL)
        coverage=self.sum_frontier(self.size*good)/self.n
        utility=self.sum_frontier(self.utility[:,t]*good)/self.n
        return coverage,np.maximum(0,utility)

    def optimum(self,coverage,u,cap=None,minimum=0.):
        k=np.arange(1,self.n)
        eligible=k[coverage+TOL>=minimum]
        if cap is not None:eligible=eligible[eligible<=cap]
        if not len(eligible):return None
        ix=eligible-1
        order=np.lexsort((eligible,self.singletons[ix],-coverage[ix].round(12),-u[ix].round(12)))
        return int(eligible[order[0]])

    def labels(self,k):
        if k not in self._labels:
            self._labels[k]=cut_tree(self.tree,n_clusters=k).ravel()
        return self._labels[k]

    def brief(self,t=2,a=.9):
        c,u=self.curve(t,a)
        k=self.optimum(c,u)
        return dict(k=k,coverage=c[k-1],utility=u[k-1],singletons=int(self.singletons[k-1]))


def describe(y,graph):
    rows=[];taus=CFG['taus']
    for c in np.unique(y):
        idx=np.flatnonzero(y==c)
        size=len(idx)
        row=dict(cluster=int(c),n=size,pairs=size*(size-1)//2)
        if size>1:
            v=graph.dense[np.ix_(idx,idx)][np.triu_indices(size,1)]
            md,q90,q95=np.quantile(v,[.5,.9,.95],method='inverted_cdf')
            row.update(mean=v.mean(),median=md,q90=q90,q95=q95,diameter=v.max())
            for tau in taus:
                row[f'F{int(round(tau*100))}']=np.mean(v<=tau+TOL)
        rows.append(row)
    return rows


def sensitivity_rows(rows,n):
    result=[]
    for tau in CFG['taus']:
        sizes=np.array([r['n'] for r in rows])
        f=np.array([r.get('F'+str(round(100*tau)),np.nan) for r in rows])
        paired=sizes>1
        for alpha in CFG['alphas']:
            good=paired & (f>=alpha-TOL)
            result.append(dict(tau=tau,alpha=alpha,coverage=sizes[good].sum()/n,
                       covered_uik=int(sizes[good].sum()),good_clusters=int(good.sum()),
                       F_overall=np.average(f[paired],weights=sizes[paired]) if paired.any() else np.nan,
                       worst_F=np.min(f[paired]) if paired.any() else np.nan))
    return result


def passes_primary(g):
    return g[(g['repr']=='pool')&(g.q99<=CFG['primary_q99']+TOL)&(g.risk_5<=CFG['primary_risk']+TOL)]


def propose(eligible,brief,full):
    # Conservative empirical comparisons, no inferred non-inferiority margin.
    ref=brief[full,'pool']
    candidates=[]
    for _,g in eligible.iterrows():
        k=int(g['mask']); v=brief[k,'pool']
        if (v['utility']+TOL>=ref['utility'] and v['coverage']+TOL>=ref['coverage'] and
            v['singletons']<=ref['singletons'] and v['k']<=ref['k']):
            candidates.append((int(g.dimension),-round(v['utility'],12),-round(v['coverage'],12),
                               -round(g.local10,12),round(g.q99,12),k))
    return min(candidates)[-1] if candidates else full


def bank(p,geometry):
    full=2**p.shape[1]-1
    use=passes_primary(geometry)
    plans={(int(r['mask']),r['repr']) for _,r in use.iterrows()}
    for _,r in geometry.iterrows():
        if set(r.sources.split('|')) & {'full','mean','variance','laplacian','pilot_q95'}:
            plans.add((int(r['mask']),r['repr']))
    return sorted(plans),use,full


def main():
    import argparse
    from time import perf_counter
    ap=argparse.ArgumentParser();ap.add_argument('--tables',type=Path,required=True);args=ap.parse_args()
    for key,file in FILES.items():
        start=perf_counter();out=HERE/'results'/key
        f,x,p,names=read_file(args.tables/file);graph=PairGraph(p);n,d=p.shape
        geo=pd.read_csv(out/'geometry.csv');plans,eligible,full=bank(p,geo)
        brief={};cluster_rows=[];detail=[];summaries=[];grid=[];curves=[];operating=[];assign={}
        for k,rep in plans:
            s=parts(k,d); z=aggregate(p,s) if rep=='pool' else p[:,s]
            cut=Cuts(graph,z); b=cut.brief();brief[k,rep]=b
            cond=(int(k),rep)
            base=dict(mask=k,representation=rep,selected=codes(s),m=len(s),
                      columns=z.shape[1],dimension=d-1 if k==full else len(s))
            c,u=cut.curve(2,.9); kk=np.arange(1,n)
            curves.append(pd.DataFrame(dict(mask=k,representation=rep,k=kk,coverage=c,utility=u,singletons=cut.singletons)))
            for t,tau in enumerate(CFG['taus']):
                for a in CFG['alphas']:
                    cc,uu=cut.curve(t,a);best=cut.optimum(cc,uu)
                    operating.append(dict(**base,tau=tau,alpha=a,k=best,coverage=cc[best-1],
                                          utility=uu[best-1],singletons=cut.singletons[best-1]))
            for cap in [None,*CFG['operational_caps']]:
                for mc in CFG['coverage_scenarios']:
                    opt=cut.optimum(c,u,cap,mc)
                    grid.append(dict(**base,cap=cap,min_coverage=mc,k=opt,
                                coverage=c[opt-1] if opt else np.nan,utility=u[opt-1] if opt else np.nan))
            for tag,level in [('fixed',CFG['fixed_k']),('auto',b['k'])]:
                y=cut.labels(level)
                assign[f'{k}.{rep}.{tag}']=y
                rows=describe(y,graph); sized=np.array([r['n'] for r in rows])
                ctx=dict(**base,mode=tag,k=level)
                cluster_rows.extend(dict(**ctx,**v) for v in rows)
                sen=sensitivity_rows(rows,n)
                detail.extend(dict(**ctx,**v) for v in sen)
                working=next(v for v in sen if v['tau']==CFG['tau'] and v['alpha']==CFG['alpha'])
                assert abs(working['coverage']-c[level-1])<1e-10
                summaries.append(dict(**ctx,**working,utility=u[level-1],singletons=int(sum(sized==1)),
                                      singleton_cluster_fraction=np.mean(sized==1),uik_singleton_fraction=sum(sized==1)/n,
                                      min_size=sized.min(),median_size=np.median(sized),max_size=sized.max()))
        proposal=propose(eligible,brief,full)
        pd.concat(curves,ignore_index=True).to_csv(out/'all_cuts.csv.gz',index=False,float_format='%.10g')
        pd.concat([f[['source_line','uik']],pd.DataFrame(assign)],axis=1).to_csv(out/'assignments.csv.gz',index=False)
        for name,rows in [('clusters',cluster_rows),('sensitivity',detail),('partitions',summaries),
                          ('sensitivity_reoptimized',operating),('operational_limits',grid)]:
            write(out/(name+'.csv'),rows)
        log=dict(plans=len(plans),work_eligible=len(eligible),initial_proposal=int(proposal),seconds=perf_counter()-start)
        (out/'trees.json').write_text(json.dumps(log,indent=2))
        print(key,log,brief[full,'pool'],brief[proposal,'pool'],flush=True)

if __name__=='__main__': main()
