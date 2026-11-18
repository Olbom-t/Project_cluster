"""Clustering and within-cluster distributions."""

import numpy as np
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from scipy.spatial.distance import squareform
from core import CFG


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


