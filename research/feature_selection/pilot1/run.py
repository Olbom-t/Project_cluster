"""One independent clustering per complete file, with one row per precinct."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score

from certify import certify
from cluster import cluster_fit, group_scores
from core import (CFG, HERE, METRICS, aggregate, codes, digest, distances, metric_analysis,
                  neighbours, overlap, read_file, save_table)
from selection import search


def choose(p, all_sizes=False, out=None):
    methods, starting = search(p, CFG['seed'], out=out)
    target = p.shape[1]//2
    rows = []
    sizes = starting if all_sizes else [target]
    for size in sizes:
        row = certify(p, size, starting[size])
        if size == target:
            methods['exact'] = tuple(int(c)-1 for c in row['selected'].split())
        rows.append(row)
    if out is not None:
        save_table(out, 'all_pair_certificate', rows)
    return methods


def geometry(p, methods, out):
    rows = []
    h = CFG['graph_neighbours']
    for metric in METRICS:
        base = distances(p, metric)
        ranks = rankdata(base.round(12))
        local = neighbours(squareform(base),h)
        scores = {}
        cases = dict(methods)
        if p.shape[1]==4 and metric=='TV':
            for m in (1,2):
                cases.update({f'mask_{codes(s)}':s for s in combinations(range(4),m)})
        for name, s in cases.items():
            if s not in scores:
                reduced = distances(aggregate(p,s),metric)
                if np.max(reduced-base)>1e-9:
                    raise ArithmeticError('Expansion under pooling')
                loss = np.maximum(0,base-reduced)
                result = dict(pairs=len(base), mean_loss=loss.mean(),max_loss=loss.max(),
                              q95_loss=np.quantile(loss,.95,method='inverted_cdf'),
                              spearman=np.corrcoef(ranks,rankdata(reduced.round(12)))[0,1],
                              overlap_10=overlap(local,neighbours(squareform(reduced),h),h))
                if metric=='TV':
                    for t in CFG['tv_scenarios']:
                        near=reduced<=t+1e-12
                        false=np.count_nonzero(near & (base>t+1e-12))
                        result[f'n_close_{t}']=near.sum()
                        result[f'n_false_{t}']=false
                        result[f'false_rate_{t}']=false/near.sum() if near.any() else np.nan
                scores[s]=result
            rows.append(dict(method=name,selected=codes(s),metric=metric,**scores[s]))
    save_table(out,'geometry',rows)


def cluster_whole(p, frame, methods, out):
    truth=squareform(distances(p,'TV'))
    summaries=[]; groups=[]; auto=[]; reference={}
    labels_wide=frame[['source_line','uik']].copy()
    for selected in dict.fromkeys(methods.values()):
        names=[name for name,s in methods.items() if s==selected]
        x=aggregate(p,selected)
        for metric in METRICS if any(n in ('full','exact') for n in names) else ('TV',):
            matrix=squareform(distances(x,metric))
            algorithms=('complete','average','kmedoids') if metric=='TV' else ('complete',)
            for algorithm in algorithms:
                solutions=cluster_fit(matrix,algorithm,CFG['fixed_k'],
                                      include_cut=(algorithm=='complete' and metric=='TV'))
                results={}
                for level,(y,_) in solutions.items():
                    summary,each=group_scores(y,truth,details=True)
                    assert sum(c['n'] for c in each)==len(frame)
                    if level!='height':
                        assert summary['k_observed']==int(level)
                    results[level]=(y,summary,each)
                coverage={k:results[str(k)][1]['coverage_good_min5_0.05'] for k in CFG['fixed_k']}
                feasible=[k for k,v in coverage.items() if v>=CFG['f_scenario']]
                chosen=min(feasible) if feasible else min(coverage,key=lambda k:(-coverage[k],k))
                for name in names:
                    if metric!='TV' and name not in ('full','exact'):
                        continue
                    ctx=dict(method=name,selected=codes(selected),algorithm=algorithm,metric=metric)
                    auto.append(dict(**ctx,k=chosen,criterion_met=bool(feasible),coverage=coverage[chosen]))
                    for level,(y,summary,each) in results.items():
                        key=f'{name}.{metric}.{algorithm}.{level}'
                        labels_wide[key]=y
                        summaries.append(dict(**ctx,level=level,auto_grid=level==str(chosen),**summary))
                        groups.extend(dict(**ctx,level=level,**c) for c in each)
                        if level==str(CFG['stability_k']) and metric=='TV':
                            reference[name,algorithm]=y
    labels_wide.to_csv(out/'assignments.csv',index=False,encoding='utf-8-sig')
    save_table(out,'cluster_summary',summaries)
    save_table(out,'clusters',groups)
    save_table(out,'automatic_k',auto)
    return reference


def sensitivity(counts, methods, reference, out):
    # All precincts are retained on every run. Perturb ballot counts only.
    rng=np.random.default_rng(CFG['seed']+30)
    size=np.maximum(1,np.rint(CFG['stability_ballot_fraction']*counts.sum(axis=1)).astype(int))
    rows=[]; sets=[]; labels={k:[] for k in reference}
    truth=squareform(distances(counts/counts.sum(axis=1)[:,None],'TV'))
    for rep in range(CFG['stability_repeats']):
        sampled=np.stack([rng.multivariate_hypergeometric(v,int(n)) for v,n in zip(counts,size)])
        assert np.array_equal(sampled.sum(axis=1),size)
        x=sampled/size[:,None]
        chosen=choose(x)
        sets.append(chosen)
        cache={}
        for method,s in chosen.items():
            if s not in cache:
                matrix=squareform(distances(aggregate(x,s),'TV'))
                k=CFG['stability_k']
                cache[s]={alg:cluster_fit(matrix,alg,[k])[str(k)][0] for alg in ('complete','average','kmedoids')}
            for alg,y in cache[s].items():
                key=(method,alg); labels[key].append(y)
                rows.append(dict(repeat=rep,method=method,algorithm=alg,n=len(y),selected=codes(s),
                                 ari_to_original=adjusted_rand_score(reference[key],y)))
    stats=[]; per=[]
    for (method,alg),ys in labels.items():
        initial=reference[method,alg]
        js=[]
        for a,b in combinations(sets,2):
            s,t=set(a[method]),set(b[method])
            js.append(len(s&t)/len(s|t))
        ari=[adjusted_rand_score(a,b) for a,b in combinations(ys,2)]
        _,clusters=group_scores(initial,truth)
        ncovered=0
        for c in clusters:
            members=initial==c['cluster']; best=[]
            for y in ys:
                intersection=np.bincount(y[members],minlength=int(y.max()+1))
                union=c['n']+np.bincount(y,minlength=len(intersection))-intersection
                best.append(np.max(intersection/union))
            j=np.mean(best)
            f=c.get('F_0.05',np.nan)
            if c['n']>=5 and f>=CFG['f_scenario'] and j>=CFG['stability_overlap_scenario']:
                ncovered+=c['n']
            per.append(dict(method=method,algorithm=alg,cluster=c['cluster'],n=c['n'],F05=f,mean_best_jaccard=j))
        stats.append(dict(method=method,algorithm=alg,n=len(counts),mean_jaccard_masks=np.mean(js),
                         mean_ari_between_repeats=np.mean(ari),mean_ari_to_original=np.mean([
                         adjusted_rand_score(initial,y) for y in ys]),stable_homogeneous_coverage=ncovered/len(counts)))
    save_table(out,'stability',stats)
    save_table(out,'stability_by_cluster',per)
    save_table(out,'stability_repeats',rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tables',required=True,type=Path)
    ap.add_argument('--out',type=Path,default=HERE/'results')
    args=ap.parse_args()
    for key,name in CFG['datasets'].items():
        out=args.out/key
        out.mkdir(exist_ok=True,parents=True)
        path=args.tables/name
        f,counts,p,names=read_file(path)
        if f.uik.duplicated().any() or f.source_line.duplicated().any():
            raise ValueError('Repeated precinct in working table')
        metric_analysis(f,counts,p,names,out)
        print(key,'metrics',len(f),flush=True)
        methods=choose(p,all_sizes=True,out=out)
        print(key,'certified',flush=True)
        ref=cluster_whole(p,f,methods,out)
        print(key,'all precincts clustered',flush=True)
        geometry(p,methods,out)
        sensitivity(counts,methods,ref,out)
        info=dict(n=len(f),pairs=len(f)*(len(f)-1)//2,table_sha256=digest(path),
                  config_sha256=digest(HERE/'config.json'),python=platform.python_version(),
                  versions={k:version(k) for k in ('numpy','scipy','scikit-learn','pandas','matplotlib')})
        (out/'run.json').write_text(json.dumps(info,indent=2))
        print(key,'complete',flush=True)


if __name__=='__main__':
    main()
