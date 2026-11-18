"""I/O, territorial splits and distances for the two development files."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import rankdata
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / 'config.json').read_text())
METRICS = ('TV', 'H', 'JSroot')


def read_file(path):
    frame = pd.read_csv(path, encoding='utf-8-sig')
    names = [s for s in frame if s.startswith('votes | ')]
    counts = frame[names].to_numpy(dtype=int)
    nvalid = frame.valid.to_numpy()
    if np.any(counts < 0) or np.any(nvalid <= 0) or not np.array_equal(counts.sum(1), nvalid):
        raise ValueError(f'Invalid counts in {path}')
    return frame, counts, counts / nvalid[:, None], [s[8:] for s in names]


def split_tik(frame):
    rng = np.random.default_rng(CFG['seed'])
    groups = rng.permutation(sorted(frame.tik.unique()))
    n = round(len(groups) * CFG['territorial_fraction_for_each_probe_and_reserve'])
    membership = {g: ('reserve' if i < n else 'probe' if i < 2*n else 'fit')
                  for i, g in enumerate(groups)}
    return frame.tik.map(membership).to_numpy()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_table(out, name, rows):
    pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False, encoding='utf-8-sig',
                              float_format='%.12g')


def distances(x, metric, y=None):
    if metric == 'TV':
        key, scale = 'cityblock', 0.5
    elif metric == 'H':
        key, scale = 'euclidean', 1 / np.sqrt(2)
        x = np.sqrt(x)
        if y is not None:
            y = np.sqrt(y)
    elif metric == 'JSroot':
        key, scale = 'jensenshannon', 1 / np.sqrt(np.log(2))
    else:
        raise ValueError(metric)
    z = (pdist(x, key) if y is None else cdist(x, y, key)) * scale
    if metric == 'JSroot':
        # Relative-entropy summands in the fast library path can cancel for
        # coincident or almost coincident compositions. Recompute those pairs.
        bad = (z < 1e-7) | ~np.isfinite(z)
        if bad.any():
            if y is None:
                starts = np.arange(len(x)) * (2*len(x)-np.arange(len(x))-1) // 2
                offsets = np.flatnonzero(bad)
                a = np.searchsorted(starts,offsets,side='right')-1
                b = a+1+(offsets-starts[a])
                left,right=x[a],x[b]
            else:
                a,b=np.nonzero(bad)
                left,right=x[a],y[b]
            mass=left+right
            t=np.divide(left-right,mass,out=np.zeros_like(mass),where=mass>0)
            term=xlogy(1+t,1+t)+xlogy(1-t,1-t)
            small=abs(t)<1e-4
            term[small]=t[small]**2+t[small]**4/6
            z[bad]=np.sqrt((mass*term).sum(axis=1)/(4*np.log(2)))
    if not np.isfinite(z).all():
        raise ArithmeticError(f'Nonfinite {metric}')
    return z


def aggregate(x, selected):
    rest = sorted(set(range(x.shape[1])) - set(selected))
    if not rest:
        return x
    return np.column_stack((x[:, selected], x[:, rest].sum(axis=1)))


def neighbours(dense, h):
    # Source-row order resolves distance ties at machine precision.
    temp = dense.round(12)
    np.fill_diagonal(temp, np.inf)
    return np.argsort(temp, axis=1, kind='stable')[:, :h]


def overlap(a, b, h):
    shared = (a[:, :h, None] == b[:, None, :h]).any(axis=2).sum(axis=1)
    return float(shared.mean()/h)


def codes(s):
    return ' '.join(str(j+1) for j in sorted(s))


def metric_analysis(frame, counts, p, names, out):
    dist = {m: distances(p, m) for m in METRICS}
    ranks = {m: rankdata(v.round(12), method='average') for m, v in dist.items()}
    max_h = max(CFG['neighbours'])
    near = {m: neighbours(squareform(v), max_h) for m, v in dist.items()}
    summary, agree, examples, cdf = [], [], [], []
    for m, v in dist.items():
        row = dict(metric=m, pairs=len(v), mean=v.mean())
        row.update({f'q{q}': np.quantile(v, q/100, method='inverted_cdf')
                    for q in (1, 10, 25, 50, 75, 90, 95, 99, 100)})
        summary.append(row)
        ordered = np.sort(v)
        for t in np.linspace(0, 1, 501):
            cdf.append(dict(metric=m, threshold=t, fraction=np.searchsorted(ordered, t+1e-12, 'right')/len(v)))
    for m, k in combinations(METRICS, 2):
        row = dict(first=m, second=k, spearman=np.corrcoef(ranks[m], ranks[k])[0, 1])
        row.update({f'overlap_{h}': overlap(near[m], near[k], h) for h in CFG['neighbours']})
        agree.append(row)
    i, j = np.triu_indices(len(p), 1)
    tv = dist['TV']
    examples_idx = [(f'tv_near_{t}', np.argmin(abs(tv-t))) for t in CFG['example_tv_targets']]
    lo, hi = CFG['example_same_tv_band']
    band = np.flatnonzero((tv >= lo) & (tv <= hi))
    for func, label in [(np.argmin, 'small_H'), (np.argmax, 'large_H')]:
        examples_idx.append((f'same_tv_{label}', band[func(dist['H'][band])]))
    for label, ix in examples_idx:
        a, b = i[ix], j[ix]
        ex = dict(example=label)
        for tag, idx in [('a', a), ('b', b)]:
            s = frame.iloc[idx]
            ex.update({f'uik_{tag}': s.uik, f'tik_{tag}': s.tik, f'line_{tag}': s.source_line,
                       f'valid_{tag}': int(s.valid), f'counts_{tag}': json.dumps(counts[idx].tolist()),
                       f'percent_{tag}': json.dumps((100*p[idx]).round(4).tolist())})
        ex.update({m: v[ix] for m,v in dist.items()})
        ex.update({f'percentile_{m}': 100*ranks[m][ix]/len(tv) for m in METRICS})
        ex.update({f'tv_pass_{t}': bool(tv[ix]<=t+1e-12) for t in CFG['tv_scenarios']})
        examples.append(ex)
    for fn, rows in [('metric_summary',summary),('metric_agreement',agree),('examples',examples),
                     ('distance_cdf',cdf)]:
        save_table(out, fn, rows)
    (out/'components.json').write_text(json.dumps(dict(enumerate(names,1)),ensure_ascii=False,indent=2))
