"""Selection before clustering. Indices start at zero internally."""
from itertools import combinations
from math import ceil
import numpy as np
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from core import CFG, METRICS, aggregate, codes, distances, neighbours, overlap, save_table


def pairs_for_search(p, seed):
    n, d = p.shape
    a, b = np.triu_indices(n, 1)
    if d > 4 and len(a) > CFG['duma_search_pairs']:
        subset = np.random.default_rng(seed).choice(len(a), CFG['duma_search_pairs'], replace=False)
        a, b = a[subset], b[subset]
    dif = (p[a]-p[b]).T.copy()
    return dif.clip(min=0), (-dif).clip(min=0)


def loss_score(pos_sum, neg_sum):
    loss = np.minimum(pos_sum, neg_sum)
    k = ceil(CFG['loss_quantile']*len(loss))-1
    return float(np.partition(loss,k)[k]), float(loss.mean())


def order_key(score, selected):
    # Quantise roundoff only for reproducible tie breaking.
    return (round(score[0],12), round(score[1],12), selected)


def exhaustive(p, seed):
    pos, neg = pairs_for_search(p, seed)
    d, m = pos.shape
    allparts = tuple(range(d))
    scores = {}

    def visit(start, removed, ps, ns):
        chosen = tuple(j for j in allparts if j not in removed)
        scores[chosen] = loss_score(ps, ns)
        for j in range(start,d):
            visit(j+1, removed+(j,), ps+pos[j], ns+neg[j])

    visit(0, (), np.zeros(m), np.zeros(m))
    return scores, m


def greedy_path(score, d, direction):
    chosen = () if direction == 'forward' else tuple(range(d))
    path = {}
    for _ in range(d-1):
        if direction == 'forward':
            choices = [tuple(sorted((*chosen, j))) for j in range(d) if j not in chosen]
        else:
            choices = [tuple(k for k in chosen if k != j) for j in chosen]
        chosen = min(choices, key=lambda s: order_key(score(s), s))
        path[len(chosen)] = chosen
    return path


def filter_sets(p, target):
    variance = p.var(axis=0)
    nn = neighbours(squareform(distances(p,'TV')),CFG['graph_neighbours'])
    graph = np.zeros((len(p), len(p)),dtype=bool)
    graph[np.arange(len(p))[:,None], nn] = True
    a,b = np.where(np.triu(graph|graph.T,1))
    degree = np.bincount(np.r_[a,b],minlength=len(p))
    center = np.average(p, axis=0, weights=degree)
    denom = (degree[:,None]*(p-center)**2).sum(axis=0)
    roughness = ((p[a]-p[b])**2).sum(axis=0)
    lap = np.divide(roughness,denom,out=np.full_like(denom,np.inf),where=denom>0)
    return {'variance': tuple(sorted(np.argsort(-variance,kind='stable')[:target])),
            'laplacian': tuple(sorted(np.argsort(lap,kind='stable')[:target]))}


def search(p, seed, out=None, prefix='fit'):
    scores, n_pairs = exhaustive(p,seed)
    d = p.shape[1]
    full = tuple(range(d))
    by_size = {m:min(combinations(range(d),m),key=lambda s:order_key(scores[s],s))
               for m in range(1,d-1)}
    forward = greedy_path(scores.__getitem__,d,'forward')
    back = greedy_path(scores.__getitem__,d,'backward')
    if out is not None:
        save_table(out,prefix+'_subset_scores',[
            dict(selected=codes(s), size=len(s), q95_loss=v[0],mean_loss=v[1],pairs=n_pairs)
            for s,v in scores.items() if 0<len(s)<=d-2 or s==full])
        save_table(out,prefix+'_paths',[
            dict(size=m,search=method,selected=codes(s),q95_loss=scores[s][0],mean_loss=scores[s][1],
                 gap_q95=scores[s][0]-scores[by_size[m]][0],pairs=n_pairs)
            for m in by_size for method,s in [('exact',by_size[m]),('forward',forward[m]),
                                              ('backward',back[m])]])
    m = d//2
    methods = dict(full=full,**filter_sets(p,m),exact=by_size[m],forward=forward[m],backward=back[m])
    return methods, by_size


def inspect_subsets(p, frame, trained, best, out):
    d = p.shape[1]
    cases = [(k,v) for k,v in trained.items()]
    cases += [(f'best_size_{m}',s) for m,s in best.items()]
    if d==4:
        cases += [('all_'+codes(s),s) for m in (1,2) for s in combinations(range(d),m)]
    h = CFG['graph_neighbours']
    ds = {m:distances(p,m) for m in METRICS}
    near = {m:neighbours(squareform(z),h) for m,z in ds.items()}
    rows, witnesses = [], []
    i,j = np.triu_indices(len(p),1)
    for name,s in cases:
        x = aggregate(p,s)
        for metric,full in ds.items():
            reduced = distances(x,metric)
            loss = full-reduced
            if loss.min() < -1e-9:
                raise ArithmeticError('Unexpected expansion after pooling')
            loss = np.maximum(0,loss)
            row = dict(method=name,metric=metric,selected=codes(s),pairs=len(full),
                       mean_loss=loss.mean(),q95_loss=np.quantile(loss,.95,method='inverted_cdf'),
                       max_loss=loss.max(), rank_corr=spearmanr(full.round(12),reduced.round(12)).statistic,
                       overlap_10=overlap(near[metric],neighbours(squareform(reduced),h),h))
            if metric=='TV':
                for t in CFG['tv_scenarios']:
                    near_reduced=reduced<=t+1e-12
                    row[f'n_close_{t}']=near_reduced.sum()
                    row[f'false_among_close_{t}']=(np.mean(full[near_reduced]>t+1e-12)
                                                   if near_reduced.any() else np.nan)
                if name=='exact':
                    ix = int(np.argmax(loss))
                    witnesses.append(dict(selected=codes(s),uik_a=frame.iloc[i[ix]].uik,
                        uik_b=frame.iloc[j[ix]].uik,full_tv=full[ix],pooled_tv=reduced[ix],
                        p_a=p[i[ix]].tolist(),p_b=p[j[ix]].tolist(),loss=loss[ix]))
            rows.append(row)
    save_table(out,'probe_geometry',rows)
    save_table(out,'probe_loss_witness',witnesses)
