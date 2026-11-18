"""Linkage, neighbourhood size, random medoid starts and the adaptive-cut diagnostic."""
import argparse
from sklearn.metrics import adjusted_rand_score
from shared import *
from cluster import medoids,alternate_medoids
from scipy.spatial.distance import squareform
from trees import PairGraph,Cuts,describe,sensitivity_rows
from adaptive import prune
from stability import best_overlap


def random_medoids(matrix,k,rng):
    centers=rng.choice(len(matrix),k,replace=False)
    for step in range(200):
        y=matrix[:,centers].argmin(1);y[centers]=np.arange(k)
        update=medoids(matrix,y)
        if np.array_equal(update,centers):return y
        centers=update
    raise RuntimeError('Medoid starts did not converge')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tables',type=Path,required=True);args=ap.parse_args()
    for key,file in FILES.items():
        out=HERE/'results'/key;f,counts,p,_=read_file(args.tables/file);n,d=p.shape
        graph=PairGraph(p);geo=pd.read_csv(out/'geometry.csv');full=2**d-1
        proposal=json.loads((out/'trees.json').read_text())['initial_proposal']
        half=int(geo[(geo['repr']=='pool')&(geo.m==d//2)&geo.sources.str.contains('mean')].iloc[0]['mask'])
        rows=[];scores=[];jstats=[];gd=[];aparts=[]; agroups=[]
        for h in (5,10,20):
            idx=exact_neighbours(p,h); edges=np.zeros((n,n),bool);edges[np.arange(n)[:,None],idx]=True
            a,b=np.where(np.triu(edges|edges.T,1));weights=np.bincount(np.r_[a,b],minlength=n)
            den=(weights[:,None]*(p-np.average(p,weights=weights,axis=0))**2).sum(0)
            ranks=((p[a]-p[b])**2).sum(0)/den
            for m in range(1,d-1):
                s=tuple(sorted(np.argsort(ranks,kind='stable')[:m]))
                gd.append(dict(h=h,m=m,selected=codes(s),mask=mask(s)))
        for k in sorted({proposal,half,full}):
            z=aggregate(p,parts(k,d))
            y= Cuts(graph,z,primary_only=True).labels(12)
            other=Cuts(graph,z,method='average',primary_only=True).labels(12)
            mat=squareform(distances(z,'TV'))
            deterministic=alternate_medoids(mat,12)[0]
            for alg,lab in [('complete',y),('average',other),('deterministic_medoids',deterministic)]:
                s=next(v for v in sensitivity_rows(describe(lab,graph),n) if v['tau']==.05 and v['alpha']==.9)
                rows.append(dict(mask=k,algorithm=alg,k=12,ARI_to_complete=adjusted_rand_score(y,lab),**s))
            for r in range(8):
                lab=random_medoids(mat,12,np.random.default_rng(CFG['seed']+r))
                s=next(v for v in sensitivity_rows(describe(lab,graph),n) if v['tau']==.05 and v['alpha']==.9)
                scores.append(dict(mask=k,repeat=r,ARI_to_deterministic=adjusted_rand_score(deterministic,lab),**s))
        adaptive_labels=pd.read_csv(out/'adaptive_assignments.csv')
        for k in sorted({proposal,full}):
            z=aggregate(p,parts(k,d));cu=Cuts(graph,z,primary_only=True)
            c,u,lab=prune(cu,100,2,.9,graph)
            ref={}
            for cap in CFG['operational_caps']:ref['cap_'+str(cap)]=adaptive_labels[f'{k}.{cap}'].to_numpy()
            for target in CFG['coverage_scenarios'][1:]:
                poss=np.flatnonzero(c[1:]/n>=target-TOL)+1
                if len(poss):ref[f'target{round(100*target)}']=lab(int(poss[0]))
            bycluster={t:[] for t in ref}
            for r in range(8):
                rng=np.random.default_rng(CFG['seed']+r)
                sizes=np.maximum(1,np.rint(.8*counts.sum(1)).astype(int))
                samp=np.stack([rng.multivariate_hypergeometric(row,int(s)) for row,s in zip(counts,sizes)])
                q=samp/sizes[:,None]
                cg=PairGraph(q);tree=Cuts(cg,aggregate(q,parts(k,d)),primary_only=True)
                c2,u2,lab2=prune(tree,100,2,.9,cg)
                for t,v in ref.items():
                    if t.startswith('target'):
                        target=int(t.removeprefix('target'))/100
                        feasible=np.flatnonzero(c2[1:]/n>=target-TOL)+1
                        kk=int(feasible[0]) if len(feasible) else None
                    else:
                        cap=int(t.split('_')[1]);kk=min(range(1,cap+1),key=lambda j:(-c2[j],-round(u2[j],12),j))
                    if kk is None:
                        jstats.append(dict(mask=k,scenario=t,repeat=r,feasible=False,k=np.nan,ARI=np.nan));continue
                    l=lab2(kk);bycluster[t].append(best_overlap(v,l))
                    jstats.append(dict(mask=k,scenario=t,repeat=r,feasible=True,k=kk,ARI=adjusted_rand_score(v,l)))
            for t,v in ref.items():
                stats=describe(v,graph);overlaps=bycluster[t]
                for s in stats:
                    agroups.append(dict(mask=k,scenario=t,**s,mean_best_J=np.mean([x[s['cluster']] for x in overlaps]) if overlaps else np.nan))
                aparts.append(dict(mask=k,scenario=t,groups=len(stats),replicates_feasible=len(overlaps),
                                   **next(x for x in sensitivity_rows(stats,n) if x['tau']==.05 and x['alpha']==.9)))
        for name,data in [('alternative_algorithms',rows),('random_starts',scores),('laplacian_h',gd),
                         ('adaptive_stability',jstats),('adaptive_detailed_clusters',agroups),('adaptive_outputs',aparts)]:
            write(out/(name+'.csv'),data)
        print(key,'tested',flush=True)

if __name__=='__main__':main()
