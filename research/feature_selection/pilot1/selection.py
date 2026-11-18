"""Selection before clustering. Indices start at zero internally."""
from itertools import combinations
from math import ceil
import numpy as np
from scipy.spatial.distance import squareform
from core import CFG, codes, distances, neighbours, save_table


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


def search(p, seed, out=None, prefix='initial'):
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
            for m in by_size for method,s in [('exhaustive_pair_screen',by_size[m]),('forward',forward[m]),
                                              ('backward',back[m])]])
    m = d//2
    methods = dict(full=full,**filter_sets(p,m),exact=by_size[m],forward=forward[m],backward=back[m])
    return methods, by_size


