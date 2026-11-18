"""Preliminary comparable fixed-k, automatic and group-resampling experiments."""
from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
from core import CFG, aggregate, codes, distances, save_table
from selection import search


def medoids(matrix, labels):
    ids = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels==c)
        ids.append(idx[np.argmin(matrix[np.ix_(idx,idx)].sum(axis=1))])
    return np.array(ids)


def alternate_medoids(matrix, k):
    chosen = [np.argmin(matrix.sum(axis=1))]
    nearest = matrix[chosen[0]].copy()
    while len(chosen)<k:
        nearest[chosen] = -1
        new = np.argmax(nearest)
        chosen.append(new)
        nearest = np.minimum(nearest,matrix[new])
    chosen = np.array(chosen)
    for _ in range(100):
        y = matrix[:,chosen].argmin(1)
        y[chosen] = np.arange(k)
        updated = medoids(matrix,y)
        if np.array_equal(chosen,updated):
            return y, chosen
        chosen = updated
    raise RuntimeError('Medoid updates did not converge')


def cluster_fit(matrix, algorithm, k_values, include_cut=False):
    solutions = {}
    if algorithm=='kmedoids':
        for k in k_values:
            solutions[str(k)] = alternate_medoids(matrix,k)
    else:
        tree = linkage(squareform(matrix, checks=False),method=algorithm)
        # Positive heights can repeat. cut_tree uses a fixed merge count.
        for k in k_values:
            y = cut_tree(tree, n_clusters=k).ravel()
            solutions[str(k)] = (y,medoids(matrix,y))
        if include_cut:
            y = fcluster(tree,t=CFG['auto_diameter_scenario'],criterion='distance')-1
            solutions['height'] = (y,medoids(matrix,y))
    return solutions


def group_scores(labels, matrix, details=False):
    sizes, fractions, values, weights, rows = [], [], [], [], []
    singletons=0
    tlist=CFG['tv_scenarios']
    for c in np.unique(labels):
        ix=np.flatnonzero(labels==c)
        n=len(ix)
        row=dict(cluster=int(c),n=n)
        if n<2:
            singletons+=1
            rows.append(row)
            continue
        v=matrix[np.ix_(ix,ix)][np.triu_indices(n,1)]
        f=np.array([np.mean(v<=t+1e-12) for t in tlist])
        sizes.append(n)
        fractions.append(f)
        row.update({f'F_{t}':x for t,x in zip(tlist,f)})
        if details:
            q=np.quantile(v,[.5,.9,.95],method='inverted_cdf')
            row.update(mean=v.mean(),median=q[0],q90=q[1],q95=q[2],diameter=v.max())
            grid = np.arange(0,1.001,.01)
            cdf = np.searchsorted(np.sort(v),grid+1e-12,'right') / len(v)
            row.update({f'cdf_{t:.2f}': fraction for t,fraction in zip(grid,cdf)})
            values.append(v)
            weights.append(np.full(len(v),n/len(v)))
        rows.append(row)
    sizes=np.array(sizes,dtype=int)
    fractions=np.array(fractions).reshape(-1,len(tlist))
    total=len(labels)
    summary=dict(n=total,k_observed=len(rows),singletons=singletons,pairable_coverage=sizes.sum()/total,
                 fraction_uik_groups_lt5=(singletons+sizes[sizes<5].sum())/total,
                 min_n=min(r['n'] for r in rows),max_n=max(r['n'] for r in rows))
    for j,t in enumerate(tlist):
        good=fractions[:,j]>=CFG['f_scenario']-1e-12
        summary[f'F_{t}']=np.average(fractions[:,j],weights=sizes) if len(sizes) else np.nan
        summary[f'worst_F_{t}']=fractions[:,j].min() if len(sizes) else np.nan
        for limit in CFG['minimum_support_scenarios']:
            summary[f'coverage_good_min{limit}_{t}']=sizes[good & (sizes>=limit)].sum()/total
    if details and len(sizes):
        v=np.concatenate(values); w=np.concatenate(weights)
        order=np.argsort(v); cumulative=np.cumsum(w[order])
        for q in (50,90,95):
            summary[f'q{q}']=v[order[np.searchsorted(cumulative,cumulative[-1]*q/100)]]
        summary.update(mean=np.average(v,weights=w),diameter=v.max())
    return summary,rows


def considered(out,p,pb,frame_b,trainsets,newsets):
    dfull=[squareform(distances(x,'TV')) for x in (p,pb)]
    totals,details,auto_table,assignments=[],[],[],[]
    reference={}
    for how, data, sets in [('transfer',(p,pb),trainsets),('refit',(pb,pb),newsets)]:
        x,z=data
        truth=dfull[0] if how=='transfer' else dfull[1]
        for name,selected in sets.items():
            sx=aggregate(x,selected); sz=aggregate(z,selected)
            for metric in (['TV','H','JSroot'] if name in ('full','exact') else ['TV']):
                matrix=squareform(distances(sx,metric))
                cross=distances(sz,metric,sx) if how=='transfer' else None
                for algorithm in (['complete','average','kmedoids'] if metric=='TV' else ['complete']):
                    fits=cluster_fit(matrix,algorithm,CFG['fixed_k'],
                                     include_cut=(algorithm=='complete' and metric=='TV'))
                    evaluations=[]
                    for k in CFG['fixed_k']:
                        s,_=group_scores(fits[str(k)][0],truth)
                        evaluations.append((k,s['coverage_good_min5_0.05']))
                    feasible=[k for k,v in evaluations if v>=CFG['f_scenario']]
                    autok=min(feasible) if feasible else min(evaluations,key=lambda a:(-a[1],a[0]))[0]
                    auto_table.append(dict(task=how,method=name,metric=metric,algorithm=algorithm,
                                           k=autok,feasible=bool(feasible),training_coverage=dict(evaluations)[autok]))
                    for level,(y,md) in fits.items():
                        tested=cross[:,md].argmin(1) if how=='transfer' else y
                        ctx=dict(task=how,method=name,metric=metric,algorithm=algorithm,level=level,
                                 auto_grid=(level==str(autok)),k_fit=len(md),selected=codes(selected))
                        summary,each=group_scores(tested,dfull[1],details=True)
                        totals.append(dict(**ctx,**summary))
                        details.extend(dict(**ctx,**r) for r in each)
                        if level==str(CFG['stability_k']) and metric=='TV' and how=='transfer':
                            reference[name,algorithm]=tested
                        if (level==str(CFG['stability_k']) or level=='height') and metric=='TV':
                            assignments.extend(dict(**ctx,line=int(line),cluster=int(c))
                                for line,c in zip(frame_b.source_line,tested))
    for filename,items in [('cluster_summary',totals),('clusters',details),
                           ('automatic_k',auto_table),('probe_assignments',assignments)]:
        save_table(out,filename,items)
    return reference


def stability(out,p,pb,tiks,trained,reference):
    rng=np.random.default_rng(CFG['seed']+30)
    groups=np.unique(tiks)
    st_sets=[]; predicted={}
    folds=[]
    for rep in range(CFG['stability_repeats']):
        retained=sorted(rng.choice(groups,round(len(groups)*CFG['stability_fraction_tik']),replace=False))
        folds.append(dict(repeat=rep,tiks=' | '.join(retained)))
        x=p[np.isin(tiks,retained)]
        sets,_=search(x,CFG['seed']) # same pair-sampling rule; input UИК change
        st_sets.append(sets)
        for method,s in sets.items():
            a=aggregate(x,s); b=aggregate(pb,s)
            matrix=squareform(distances(a,'TV'))
            cross=distances(b,'TV',a)
            for alg in ('complete','average','kmedoids'):
                k=CFG['stability_k']
                _,med=cluster_fit(matrix,alg,[k])[str(k)]
                predicted.setdefault((method,alg),[]).append(cross[:,med].argmin(1))
    rows=[]; per=[]; feature_rows=[]
    truth=squareform(distances(pb,'TV'))
    for method,alg in predicted:
        ref=reference[method,alg]
        Y=predicted[method,alg]
        jacs=[]
        for a,b in combinations(st_sets,2):
            s,t=set(a[method]),set(b[method])
            jacs.append(len(s&t)/len(s|t))
        if alg=='complete':
            for j in range(p.shape[1]):
                feature_rows.append(dict(method=method,component=j+1,frequency=np.mean([j in g[method] for g in st_sets])))
        _,stats=group_scores(ref,truth)
        good_coverage={minimum:0 for minimum in CFG['minimum_support_scenarios']}
        for item in stats:
            c=item['cluster']; ix=ref==c
            best=[]
            for y in Y:
                overlaps=[np.sum(ix & (y==k))/np.sum(ix | (y==k)) for k in np.unique(y)]
                best.append(max(overlaps))
            mean_j=np.mean(best)
            for minimum in good_coverage:
                if item['n']>=minimum and item['F_0.05']>=CFG['f_scenario'] and mean_j>=CFG['stability_overlap_scenario']:
                    good_coverage[minimum]+=item['n']
            per.append(dict(method=method,algorithm=alg,cluster=c,n=item['n'],
                            f05=item.get('F_0.05'),mean_best_jaccard=mean_j))
        ari=[adjusted_rand_score(a,b) for a,b in combinations(Y,2)]
        rows.append(dict(method=method,algorithm=alg,selected=codes(trained[method]),
                         jaccard_sets_mean=np.mean(jacs),ari_mean=np.mean(ari),ari_min=np.min(ari),
                         ari_max=np.max(ari),**{f'coverage_stable_good_min{m}':n/len(pb) for m,n in good_coverage.items()}))
    for fname,values in [('stability',rows),('cluster_stability',per),('stability_tiks',folds),
                         ('feature_frequency',feature_rows)]:
        save_table(out,fname,values)
