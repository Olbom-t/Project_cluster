"""Coverage-optimal mixed-depth pruning of a complete-linkage tree at explicit budgets."""
import argparse
from math import ceil,sqrt
from shared import *
from trees import PairGraph,Cuts,describe,sensitivity_rows


def prune(cut,cap,tau_idx,alpha,graph):
    n=cut.n; good=(cut.size>1)&(cut.f[:,tau_idx]>=alpha-TOL)
    # For exactly j groups per subtree, maximise number of covered UИК, then neighbour utility.
    cov=[]; util=[]; ptr=[]
    for i,size in enumerate(cut.size):
        kmax=min(int(size),cap)
        c=np.full(kmax+1,-1,dtype=int);u=np.full(kmax+1,-np.inf)
        c[1]=int(size)*good[i];u[1]=cut.utility[i,tau_idx]*good[i]
        split=np.zeros(kmax+1,dtype=int)
        if i>=n:
            a=cut.left[i-n];b=cut.right[i-n]
            for j in range(1,min(len(cov[a]),kmax)):
                stop=min(len(cov[b])-1,kmax-j)
                ix=slice(j+1,j+stop+1)
                v=cov[a][j]+cov[b][1:stop+1]; w=util[a][j]+util[b][1:stop+1]
                better=(v>c[ix])|((v==c[ix])&(w>u[ix]+TOL))
                c[ix][better]=v[better];u[ix][better]=w[better];split[ix][better]=j
        cov.append(c);util.append(u);ptr.append(split)
    def partition(k):
        y=np.empty(n,dtype=int);number=0;stack=[(2*n-2,k)]
        while stack:
            node,count=stack.pop()
            if count==1:
                nodes=[node]
                while nodes:
                    j=nodes.pop()
                    if j<n:y[j]=number
                    else:nodes.extend((cut.left[j-n],cut.right[j-n]))
                number+=1
            else:
                left=ptr[node][count]
                stack.extend([(cut.right[node-n],count-left),(cut.left[node-n],left)])
        return y
    return cov[-1],util[-1],partition


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tables',type=Path,required=True);args=ap.parse_args()
    for key,file in FILES.items():
        out=HERE/'results'/key;df,_,p,names=read_file(args.tables/file);n,d=p.shape
        graph=PairGraph(p);bound=[];runs=[];groups=[];assign={};targets=[]
        for h,tau in enumerate(CFG['taus']):
            edges=len(graph.edges[h][0]);active=np.count_nonzero((graph.dense<=tau+TOL).sum(1)>1)
            for alpha in CFG['alphas']:
                for cap in CFG['operational_caps']:
                    covered=min(n,int(np.floor(active/sqrt(alpha)+1e-9)),int(np.floor((cap+sqrt(cap**2+8*cap*edges/alpha))/2+1e-9)))
                    target=ceil(.9*n)
                    lower=ceil(target**2/(target+2*edges/alpha)-TOL)
                    bound.append(dict(tau=tau,alpha=alpha,cap=cap,edges=edges,active=active,
                                      cover_ceiling=covered/n,min_k_for_90pct=lower))
        write(out/'universal_bounds.csv',bound)
        proposal=int(json.loads((out/'trees.json').read_text())['initial_proposal'])
        for k in sorted({proposal,2**d-1}):
            cut=Cuts(graph,aggregate(p,parts(k,d)),primary_only=True)
            c,u,partition=prune(cut,max(CFG['operational_caps']),2,CFG['alpha'],graph)
            for minimum in CFG['coverage_scenarios'][1:]:
                possible=np.flatnonzero(c[1:]/n>=minimum-TOL)+1
                level=int(possible[0]) if len(possible) else None
                targets.append(dict(mask=k,minimum=minimum,searched_through=len(c)-1,k=level,
                                    coverage=c[level]/n if level else np.nan,utility=u[level]/n if level else np.nan))
            for cap in CFG['operational_caps']:
                optimum=min(range(1,cap+1),key=lambda j:(-c[j],-round(u[j],12),j))
                y=partition(optimum); stat=describe(y,graph)
                sens=next(v for v in sensitivity_rows(stat,n) if v['alpha']==CFG['alpha'] and v['tau']==CFG['tau'])
                assert sens['covered_uik']==c[optimum] and len(stat)==optimum
                ctx=dict(mask=k,cap=cap,k=optimum)
                assign[f'{k}.{cap}']=y
                groups.extend(dict(**ctx,**s) for s in stat)
                runs.append(dict(**ctx,coverage=c[optimum]/n,utility=u[optimum]/n,
                                  singletons=sum(s['n']==1 for s in stat),worst_F=sens['worst_F']))
        write(out/'adaptive_minimum_k.csv',targets);write(out/'adaptive.csv',runs);write(out/'adaptive_clusters.csv',groups)
        pd.concat([df[['source_line','uik']],pd.DataFrame(assign)],axis=1).to_csv(out/'adaptive_assignments.csv',index=False)
        print(key,runs,flush=True)

if __name__=='__main__': main()
