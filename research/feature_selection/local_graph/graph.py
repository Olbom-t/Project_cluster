from pathlib import Path
import sys
import os
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v12_feature_trials"))
from common_fs import (
    old,
    np,
    pd,
    risks,
    extra,
    sample,
    load,
    feat,
    study,
    evaluate,
    setting,
    key,
    real_dir,
)
from numba import njit
from scipy.stats import t
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score

SCALES = (5, 10, 20, 50, 100)
FILES = list(range(1, 21)) + list(range(200, 236))


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        suffix=".tmp",
        delete=False,
    ) as target:
        try:
            pd.DataFrame(rows).to_csv(target, index=False)
            target.flush()
            target.close()
            os.replace(target.name, path)
        finally:
            Path(target.name).unlink(missing_ok=True)


def dataset(i):
    if i < 200:
        return load(i)
    sc, j = divmod(i - 200, 4)
    if sc < 8:
        c, p, z = sample(sc, 30000 + j)
    else:
        rng = np.random.default_rng(600340 + j)
        z = rng.choice(6, 180, p=[0.35, 0.15, 0.24, 0.06, 0.16, 0.04])
        p = np.array(
            [
                [0.53, 0.20, 0.17, 0.06, 0.04],
                [0.23, 0.50, 0.17, 0.06, 0.04],
                [0.18, 0.20, 0.52, 0.06, 0.04],
            ]
        )[z // 2]
        p[:, 3] += (2 * (z % 2) - 1) * 0.025
        p[:, 4] -= (2 * (z % 2) - 1) * 0.025
        c = np.stack(
            [rng.multinomial(n, v) for n, v in zip(rng.integers(500, 1600, len(z)), p)]
        )
    return (
        pd.DataFrame(
            {"source_line": np.arange(len(c)) + 2, "uik": np.arange(len(c)) + 1}
        ),
        c,
        [f"x{j + 1}" for j in range(c.shape[1])],
        p,
        z,
    )


def scales(n):
    return [h for h in SCALES if 2 * h < n]


def ordered(c, s):
    D = old.exact_matrix(c, s)
    np.fill_diagonal(D, np.inf)
    O = np.argsort(D, axis=1, kind="stable").astype("int32")
    return D, O


def fast(c, s, K):
    if len(c) < 500:
        return ordered(c, s)[1][:, :K].copy()
    x = old.counts(c, s)
    n = c.sum(1)
    p = x / n[:, None]
    tree = cKDTree(p)
    rad, _ = tree.query(p, k=K + 1, p=1)
    lists = tree.query_ball_point(p, rad[:, -1] + 1e-12, p=1)
    out = np.empty((len(c), K), np.int32)
    for i, js in enumerate(lists):
        ix = np.asarray(js)
        ix = ix[ix != i]
        dist = np.abs(x[ix] * n[i] - x[i] * n[ix, None]).sum(1) / (2 * n[i] * n[ix])
        out[i] = ix[np.lexsort((ix, dist))[:K]]
    return out


@njit(cache=True)
def jac(a, b, h):
    n = len(a)
    stamp = np.full(n, -1)
    out = np.empty(n)
    for i in range(n):
        for k in range(h):
            stamp[a[i, k]] = i
        common = 0
        for k in range(h):
            common += stamp[b[i, k]] == i
        out[i] = common / (2 * h - common)
    return out


def ranks(O):
    return np.argsort(O, axis=1).astype("int32") + 1


def metrics(base, other, h):
    F, A, RA = base
    D, B, RB = other
    n = len(A)
    ix = np.arange(n)[:, None]
    a = A[:, :h]
    b = B[:, :h]
    j = jac(a, b, h)
    pen = n * h * (2 * n - 3 * h - 1)
    loss = np.maximum((F[ix, a] - D[ix, a]).max(1), (F[ix, b] - D[ix, b]).max(1))
    mutual_a = RA[a, ix] <= h
    mutual_b = RB[b, ix] <= h
    both = (RA[b, ix] <= h) & (RA[ix, b] <= h) & mutual_b
    union = mutual_a.sum() + mutual_b.sum() - both.sum()
    return dict(
        h=h,
        J=j.mean(),
        q95=np.quantile(1 - j, 0.95),
        q99=np.quantile(1 - j, 0.99),
        worst=(1 - j).max(),
        worst_row=int(j.argmin()),
        local_tv=loss.max(),
        local_tv99=np.quantile(loss, 0.99),
        trust=1 - 2 * np.maximum(RA[ix, b] - h, 0).sum() / pen,
        continuity=1 - 2 * np.maximum(RB[ix, a] - h, 0).sum() / pen,
        mutual=both.sum() / union if union else 1.0,
        rank_shift=np.abs(RA[ix, a] - RB[ix, a]).mean() / h,
    )


def pack(c, s):
    D, O = ordered(c, s)
    return D, O, ranks(O)


def passes(r):
    return (
        r["J"] >= 0.90 - 1e-12
        and r["q95"] <= 0.30 + 1e-12
        and r["q99"] <= 0.5 + 1e-12
        and r["local_tv"] <= 0.02 + 1e-12
    )


def graph_matrix(O, h):
    n = len(O)
    W = csr_matrix(
        (np.ones(n * h), (np.repeat(np.arange(n), h), O[:, :h].ravel())), shape=(n, n)
    )
    return W.maximum(W.T)


def spectrum(O, h):
    L = laplacian(graph_matrix(O, h), normed=True)
    return (
        np.linalg.eigvalsh(L.toarray())[1]
        if len(O) <= 384
        else eigsh(
            L,
            k=2,
            which="SM",
            v0=np.linspace(0.1, 1, len(O)),
            return_eigenvectors=False,
        ).max()
    )


def screen(c, bank, order):
    atom = old.atom(c.shape[1])
    a = c[old.panel(len(c), 144)]
    base = pack(a, atom)
    hs = scales(len(a))
    rows = []
    eligible = []
    by = {}
    rs = risks(a, bank)
    d = len(atom)
    for s in sorted(bank):
        out = pack(a, s)
        stats = [metrics(base, out, h) for h in hs]
        by[s] = stats
        for r in stats:
            rows.append(
                dict(
                    s=old.name(old.remap(s, order)),
                    dim=old.coords(s, d),
                    risk=rs[s][0],
                    **r,
                )
            )
        if old.coords(s, d) < d - 1 and all(map(passes, stats)):
            eligible.append(
                (
                    old.coords(s, d),
                    max(r["q99"] for r in stats),
                    -min(r["J"] for r in stats),
                    s,
                )
            )
    best = min(eligible)[-1] if eligible else atom
    W = graph_matrix(base[1], 10)
    degree = np.asarray(W.sum(1)).ravel()
    p = a / a.sum(1, keepdims=True)
    center = p - np.average(p, axis=0, weights=degree)
    den = (degree[:, None] * center**2).sum(0)
    lap = np.divide(
        (center * (degree[:, None] * center - W @ center)).sum(0),
        den,
        out=np.ones(d),
        where=den > 0,
    )

    def merge(v):
        j, k = np.argsort(v, kind="stable")[:2]
        x, y = 1 << int(j), 1 << int(k)
        return tuple(sorted(set(atom) - {x, y} | {x + y}))

    red = [s for s in bank if old.coords(s, d) < d - 1]
    return (
        best,
        dict(
            risk=min(red, key=lambda s: (rs[s][0], s)),
            mean=merge(p.mean(0)),
            variance=merge(p.var(0)),
            laplacian=merge(-lap),
        ),
        rows,
        len(eligible),
    )
