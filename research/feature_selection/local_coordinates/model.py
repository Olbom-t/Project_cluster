"""One local linear decoder. The encoder reads ordered block sums only."""

import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "hellinger_selection"))
from noise_tree import fit as tree
import frozen as f


def matrix(blocks):
    return ((np.asarray(blocks)[:, None] >> np.arange(14)) & 1).astype(float)


def block_sums(x, blocks):
    return f.counts(x, blocks)


def route(z, nodes):
    """Apply the original training splits to unseen counts, without changing fit."""
    a = np.sqrt((z + 0.5) / (z.sum(1, keepdims=True) + z.shape[1] / 2))
    routes = {"R": np.arange(len(z))}
    y = np.full(len(z), -1)
    for node in nodes:
        path = node["path"]
        ix = routes.pop(path)
        if "label" in node:
            y[ix] = node["label"]
        else:
            left = (a[ix] @ node["axis"]) <= node["threshold"]
            routes[path + "0"] = ix[left]
            routes[path + "1"] = ix[~left]
    assert np.all(y >= 0)
    return y


def simplex(p):
    u = -np.sort(-p, axis=1)
    bias = (np.cumsum(u, axis=1) - 1) / np.arange(1, p.shape[1] + 1)
    cut = (u > bias).sum(1) - 1
    return np.maximum(p - bias[np.arange(len(p)), cut, None], 0.0)


def signal(p, n):
    if len(p) < 2:
        return np.zeros((14, 14))
    v = p.copy()
    # Leave each count-one row out of its own noise proxy.
    v[n == 1] = (p.sum(0) - p[n == 1]) / (len(p) - 1)
    a = v / np.maximum(n[:, None] - 1, 1)
    C = np.cov(p.T) - (np.diag(a.sum(0)) - a.T @ v) / len(p)
    return (C + C.T) / 2


def extra(C, s):
    b = max(s, key=int.bit_count)
    ix = np.flatnonzero(matrix([b])[0])
    if len(ix) < 2:
        return s, 0
    a = np.eye(14)[ix]
    a -= a.mean(0)
    var = ((a @ C) * a).sum(1) / (1 - 1 / len(ix))
    if var.max() <= 1e-14:
        return s, 0
    j = int(ix[var.argmax()])
    t = tuple(sorted([v for v in s if v != b] + [1 << j, b - (1 << j)]))
    return t, j + 1


def fit_local(p, C, s):
    B = matrix(s)
    T = B / np.sqrt(B.sum(1, keepdims=True))
    P = T.T @ T - 1 / 14
    w, V = np.linalg.eigh(P @ C @ P)
    ids = np.flatnonzero(w > 1.0e-14)[::-1][:3]
    V = P @ V[:, ids]
    V /= np.linalg.norm(V, axis=0)
    V *= np.sign(V[np.abs(V).argmax(0), np.arange(len(ids))])
    mu = p.mean(0)
    Z = (p - mu) @ V
    decoder = {}
    for d in range(1, len(ids) + 1):
        decoder[d] = np.linalg.lstsq(Z[:, :d], p - mu, rcond=None)[0]
    return dict(
        blocks=s,
        mu=mu,
        V=V,
        W=(B @ V) / B.sum(1, keepdims=True),
        eig=w[ids],
        decoder=decoder,
    )


def encode(totals, model):
    """totals: counts, one column per model['blocks'], in that order."""
    z = np.asarray(totals, float)
    if (
        z.ndim != 2
        or z.shape[1] != len(model["blocks"])
        or not np.isfinite(z).all()
        or (z < 0).any()
        or (z.sum(1) <= 0).any()
    ):
        raise ValueError("Invalid block counts")
    return (
        z / z.sum(1, keepdims=True) - matrix(model["blocks"]) @ model["mu"]
    ) @ model["W"]


def decode(coords, model, d):
    t = min(d, model["V"].shape[1])
    n = len(coords)
    return (
        simplex(model["mu"] + coords[:, :t] @ model["decoder"][t])
        if t
        else np.tile(model["mu"], (n, 1))
    )


def new_fit(x, blocks):
    """Fit the primary G encoder and decoder on raw training counts only."""
    p = x / x.sum(1, keepdims=True)
    return fit_local(p, signal(p, x.sum(1)), blocks)
