"""One Ward hierarchy in the Hilbert embedding of full total variation."""
from pathlib import Path
import sys
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

AREA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AREA / "dimensional_selection"))
from fast_tv import distances, critical
from dimension_fit import local_scores, old

SCALES = (3, 4, 5, 6, 8, 12, 20, 32, 50, 80)
LEVELS = (10, 15, 20)


class Hierarchy:
    def __init__(self, full_tv):
        n = len(full_tv)
        self.n = n
        self.tree = linkage(np.sqrt(squareform(full_tv, checks=False)), method="ward")
        self.children = self.tree[:, :2].astype(int)
        self.height = np.r_[np.zeros(n), self.tree[:, 2]]
        self.death = np.full(2*n-1, np.inf)
        self.death[self.children.ravel()] = np.repeat(self.tree[:, 2], 2)
        self.cuts = {}
        self.frontiers = {}

    def cut(self, k):
        if not 1 < k < self.n:
            raise ValueError("Cut requires 1 < k < n")
        if k not in self.cuts:
            root = 2*self.n-2
            threshold = root-k+1
            frontier, stack = [], [root]
            while stack:
                node = stack.pop()
                if node <= threshold:
                    frontier.append(node)
                else:
                    stack.extend(self.children[node-self.n])
            nodes = np.array(sorted(frontier))
            y = np.empty(self.n, dtype=int)
            for h,node in enumerate(nodes):
                stack = [node]
                while stack:
                    child = stack.pop()
                    if child < self.n:
                        y[child] = h
                    else:
                        stack.extend(self.children[child-self.n])
            self.frontiers[k] = nodes
            self.cuts[k] = y
        return self.cuts[k]


def fit(full_tv):
    """Select the scale without any control labels or control k."""
    model = Hierarchy(full_tv)
    fold = np.random.default_rng(97831).permutation(model.n) % 8
    stats = {}
    rows = []
    for k in SCALES:
        if k >= model.n:
            continue
        labels = model.cut(k)
        covered = np.zeros(3, dtype=int)
        group_q = []
        sizes = np.bincount(labels)
        for group,node in enumerate(model.frontiers[k]):
            if node not in stats:
                ix = np.flatnonzero(labels == group)
                q, spread = np.nan, np.inf
                if len(ix) > 1:
                    pairs, bits = distances(full_tv, ix, fold)
                    q = np.quantile(pairs, .95)
                    if q <= .20+1e-12:
                        cuts = [pairs[(bits & (1 << j)) == 0] for j in range(8)]
                        if all(v.size for v in cuts):
                            spread = np.std([np.quantile(v,.95) for v in cuts])
                        del cuts
                stats[node] = q,spread
            q,spread = stats[node]
            group_q.append(q)
            covered += sizes[group] * (q+critical(k)*spread <= np.asarray(LEVELS)/100+1e-12)
        sil,bad = local_scores(full_tv,labels)
        rows.append(dict(k=k,sil=sil,unjustified=bad,bigq=group_q[sizes.argmax()],
                         worst=np.nanmax(group_q),height_low=model.height[2*model.n-1-k],
                         height_high=model.height[2*model.n-k],
                         **{f'c{lev}':v/model.n for lev,v in zip(LEVELS,covered)}))
    pool = [r for r in rows if r['sil']>0]
    prefix = '' if pool else 'unsupported_'
    pool = pool or rows
    for level in LEVELS:
        good = [r for r in pool if r[f'c{level}']>=.90-1e-12 and r['bigq']<=level/100+1e-12]
        if good:
            return model, rows, good[0]['k'], prefix+f'C{level}'
    pool = [r for r in pool if r['bigq']<=.20+1e-12] or pool
    best = max(r['c20'] for r in pool)
    pool = [r for r in pool if r['c20']>=best-.02-1e-12]
    best = max(r['sil'] for r in pool)
    return model, rows, next(r['k'] for r in pool if r['sil']>=best-.02-1e-12), prefix+'compromise'


def fit_counts(counts):
    counts = old.validate(counts)
    if counts.shape[1] not in (4,14):
        raise ValueError("Supply the four or fourteen original ballot positions")
    full_tv = old.exact_matrix(counts,old.atom(counts.shape[1]))
    model,scales,k,reason = fit(full_tv)
    return full_tv,model,scales,k,reason
