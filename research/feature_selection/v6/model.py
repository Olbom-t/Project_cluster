"""Research primitives for stage A. All arrays contain precincts from one election."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent / "v5"))
import engine as old

PROTOCOL = json.loads((ROOT / "protocol.json").read_text())
FILES = old.FILES
KEYS = list(FILES)
MODELS = ["hyper", "multi"]
OUT = ROOT / "results"


def read(tables, key):
    return old.read_file(Path(tables) / FILES[key])


def draw(c, seed, model):
    rng = np.random.default_rng(seed)
    n = c.sum(1)
    h = np.maximum(1, np.rint(PROTOCOL["equal_draw_fraction"] * n).astype(int))
    if model not in MODELS:
        raise ValueError(f"Unknown perturbation model: {model}")
    if model == "hyper":
        return np.stack(
            [rng.multivariate_hypergeometric(x, int(m)) for x, m in zip(c, h)]
        )
    return np.stack([rng.multinomial(int(m), x / t) for x, t, m in zip(c, n, h)])


def shares(c):
    return c / c.sum(1)[:, None]


def project(p, spec, weights=None):
    if spec == "full":
        return p
    if spec == "weighted":
        return p * weights
    mode, raw = spec.split("_")
    ids = [int(x) - 1 for x in raw.split(".")]
    if mode == "soft":
        x = p.copy()
        x[:, ids] *= 0.5
        return x
    return old.project(p, None, spec)


def which_pair(train, j):
    # Minimize the worse of the two normalized reconstruction errors.
    p = shares(train)
    best = None
    for l in range(p.shape[1]):
        if l == j:
            continue
        mass = p[:, j] + p[:, l]
        r = p[:, j].mean() / mass.mean() if mass.mean() > 0 else 0.5
        mse = np.mean((p[:, j] - r * mass) ** 2)
        loss = mse / max(min(p[:, j].var(), p[:, l].var()), 1e-15)
        item = (loss, l)
        if best is None or item < best:
            best = item
    return best[1]


def distributions(y, z):
    ct = np.zeros((y.max() + 1, z.max() + 1), int)
    np.add.at(ct, (y, z), 1)
    a, b = linear_sum_assignment(-ct)
    match = np.full(ct.shape[1], -1)
    match[b] = a
    union = ct.sum(1)[:, None] + ct.sum(0)[None, :] - ct
    den = union[y, z] - 1
    peer = np.divide(ct[y, z] - 1, den, out=np.full(len(y), np.nan), where=den > 0)
    group = (ct / np.maximum(union, 1)).max(axis=1)
    return adjusted_rand_score(y, z), match[z] == y, peer, group


def raw_cut(tree, n, k):
    # Exactly n-k merges, including tied heights. Earliest leaf fixes label order.
    parent = np.arange(2 * n - 1)
    for i, (a, b, _, _) in enumerate(tree[: n - k]):
        parent[int(a)] = parent[int(b)] = n + i
    root = np.arange(2 * n - 1)
    for j in range(n + (n - k) - 1, -1, -1):
        root[j] = root[parent[j]]
    _, first, inv = np.unique(root[:n], return_index=True, return_inverse=True)
    return first.argsort().argsort()[inv]


def fits(D, ks, algorithms=("medoids", "hierarchy")):
    if "medoids" in algorithms:
        for k in ks:
            yield "medoids", k, *old.fit(D, k, "medoids")
    if "hierarchy" in algorithms:
        tree = linkage(squareform(D, checks=False), method="average")
        for k in ks:
            md = old.medoids(D, raw_cut(tree, len(D), k))
            y = D[:, md].argmin(1)
            y[md] = np.arange(k)
            yield "hierarchy", k, y, md


def assess(F, y, md):
    q, groups, *_ = old.quality(F, y, md)
    big = max(groups, key=lambda g: g["n"])
    return {
        **q,
        "large_q90": big["q90"],
        "med_size": np.median(np.bincount(y)),
        "own_ratio": q["own"] / max(F.mean(0).min(), 1e-12),
        "min_size": min(g["n"] for g in groups),
        "max_size": big["n"],
    }


def peer_average(arr):
    ok = np.isfinite(arr)
    return np.divide(
        np.nansum(arr, axis=0),
        ok.sum(0),
        out=np.full(arr.shape[1], np.nan),
        where=ok.sum(0) > 0,
    )


def front(df, columns):
    v = df[list(columns)].to_numpy() * np.array(list(columns.values()))
    return np.array(
        [
            not np.any(np.all(v <= row + 1e-12, 1) & np.any(v < row - 1e-12, 1))
            for row in v
        ]
    )


def select(
    df,
    cap=PROTOCOL["primary_concentration_cap"],
    radius=PROTOCOL["primary_relative_target"],
):
    # Separate absolute/size requirements and the cross-scenario stability objective.
    ok = (
        (df.own_ratio <= radius)
        & (df.sil > 0)
        & (df.tiny <= 0.05)
        & ((df.largest <= cap) | (df.large_q90 <= 0.05))
        & ~df.giant
    )
    # At least half of non-isolated precincts should retain half their peers.
    geometric = ok.copy()
    ok &= (df.peerweak_hyper <= 0.5) & (df.peerweak_multi <= 0.5)
    valid = df[ok].copy()
    compromise = valid.empty
    if compromise:
        valid = df[geometric].copy()
        if valid.empty:
            # Preserve the concentration limit as long as the grid permits it.
            bounded = (df.largest <= cap) | (df.large_q90 <= 0.05)
            valid = df[bounded & ~df.giant].copy()
            if valid.empty:
                valid = df.copy()
    valid = valid[
        front(
            valid,
            dict(
                own=1,
                q95=1,
                largest=1,
                sil=-1,
                hyper=-1,
                multi=-1,
                peerweak_multi=1,
                k=1,
            ),
        )
    ]
    worst = valid[["hyper", "multi"]].min(axis=1)
    near = valid[worst >= worst.max() - 0.02 - 1e-12]
    return near.sort_values(["k", "q95", "algorithm"]).iloc[0], compromise


def path(key):
    p = OUT / key
    p.mkdir(parents=True, exist_ok=True)
    return p


def save(file, rows):
    pd.DataFrame(rows).to_csv(file, index=False, float_format="%.11g")
