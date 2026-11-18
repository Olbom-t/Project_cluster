import argparse
from itertools import combinations
from time import perf_counter
from sklearn.metrics import adjusted_rand_score
from shared import *
from screen import screen, characterize
from trees import Cuts,PairGraph,bank,propose


def best_overlap(y,z):
    # Sparse contingency table; no quadratic allocation across many singletons.
    m=int(z.max())+1
    cells,inter=np.unique(y.astype(np.int64)*m+z,return_counts=True)
    a,b=cells//m,cells%m
    union=np.bincount(y)[a]+np.bincount(z)[b]-inter
    best=np.zeros(int(y.max())+1)
    np.maximum.at(best,a,inter/union)
    return best


def run_case(key,filename,tables):
    start=perf_counter();out=HERE/'results'/key
    f,counts,p,_=read_file(tables/filename);n,d=p.shape
    geo=pd.read_csv(out/'geometry.csv')
    base_plans,_,full=bank(p,geo)
    prop=int(json.loads((out/'trees.json').read_text())['initial_proposal'])
    assignments=pd.read_csv(out/'assignments.csv.gz')
    ref={(k,r,t):assignments[f'{k}.{r}.{t}'].to_numpy()
         for k,r in base_plans for t in ('fixed','auto')}
    routines={'full':(full,'pool'),'multi':(prop,'pool')}
    bm={}
    for method in ('mean','variance','laplacian'):
        g=geo[(geo.m==d//2)&(geo['repr']=='pool')&geo.sources.str.split('|',regex=False).map(lambda v:method in v)].iloc[0]
        bm[method]=int(g['mask'])
        for rep in (['pool'] if method=='mean' else ['pool','drop']):
            routines[method+'_'+rep]=(bm[method],rep)
    stat=[];groups={};routine_maps=[];series={}
    for it,frac in enumerate(CFG['ballot_fractions']):
        rng=np.random.default_rng(CFG['seed']+it)
        sizes=np.maximum(1,np.rint(frac*counts.sum(1)).astype(int))
        samples=np.stack([rng.multivariate_hypergeometric(c,int(s)) for c,s in zip(counts,sizes)])
        q=samples/sizes[:,None]; graph=PairGraph(q)
        means,by_m,source,_,truth=screen(q,primary_only=True)
        near=exact_neighbours(q,CFG['local_h'])
        eligible=[]
        for k,methods in source.items():
            if 'envelope' in methods or k==full:
                row,_=characterize(q,truth,near,k,detail=False)
                if k==full or (row['q99']<=CFG['primary_q99']+TOL and row['risk_5']<=CFG['primary_risk']+TOL):
                    eligible.append(row)
        eligible=pd.DataFrame(eligible)
        routines_now={}
        for name,(base,rep) in routines.items():
            if name in ('multi','full'):continue
            method=name.split('_')[0]
            k=next(b for b,v in source.items() if method in v and b.bit_count()==d//2)
            routines_now[name]=(k,rep)
        extra=set(routines_now.values())|{(int(k),'pool') for k in eligible['mask']}
        # All base masks at 80% for per-cluster stability; other strengths test named methods.
        original=set(base_plans) if frac==.8 else set(routines.values())
        labels={};brief={}
        for k,rep in sorted(original|extra):
            s=parts(k,d);z=aggregate(q,s) if rep=='pool' else q[:,s]
            cut=Cuts(graph,z,primary_only=True);b=cut.brief();brief[k,rep]=b
            for tag,lev in [('fixed',CFG['fixed_k']),('auto',b['k'])]:
                labels[k,rep,tag]=cut.labels(lev)
        chosen=propose(eligible,brief,full)
        routines_now.update(multi=(chosen,'pool'),full=(full,'pool'))
        def record(name,base,rep,k,representation,tag):
            y=ref[base,rep,tag];z=labels[k,representation,tag]
            score=adjusted_rand_score(y,z)
            v=dict(repeat=it,ballot_fraction=frac,name=name,base_mask=base,draw_mask=k,
                   representation=rep,mode=tag,n=len(z),k_original=int(y.max()+1),
                   k_draw=int(z.max()+1),ari=score,
                   mask_jaccard=(base&k).bit_count()/(base|k).bit_count())
            stat.append(v)
            if frac==.8:
                code=(name,base,rep,tag)
                groups.setdefault(code,[]).append(best_overlap(y,z))
                if name!='conditional_mask':series.setdefault(code,[]).append(z)
        for k,rep in original:
            for tag in ('fixed','auto'):record('conditional_mask',k,rep,k,rep,tag)
        for name,(base,rep) in routines.items():
            k,r=routines_now[name]
            for tag in ('fixed','auto'):record(name,base,rep,k,r,tag)
        routine_maps.append(dict(repeat=it,fraction=frac,eligible_masks=len(eligible),multi_mask=chosen))
        print(key,it+1,round(perf_counter()-start,1),flush=True)
    write(out/'stability_repeats.csv',stat)
    per=[]
    for (name,k,rep,tag),scores in groups.items():
        for c,v in enumerate(np.mean(scores,axis=0)):
            per.append(dict(name=name,mask=k,representation=rep,mode=tag,cluster=c,mean_best_J=v))
    write(out/'cluster_stability.csv',per)
    rows=[]
    for (name,k,rep,tag),ys in series.items():
        rows.append(dict(name=name,mask=k,representation=rep,mode=tag,
                         ari_between=np.mean([adjusted_rand_score(a,b) for a,b in combinations(ys,2)])))
    write(out/'between_repeats.csv',rows)
    write(out/'reselected.csv',routine_maps)
    (out/'stability_runtime.json').write_text(json.dumps(dict(seconds=perf_counter()-start),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tables',type=Path,required=True);args=ap.parse_args()
    for key,name in FILES.items():run_case(key,name,args.tables)
