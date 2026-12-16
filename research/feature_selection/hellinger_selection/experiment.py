"""One fixed a18 bank + dynamic proposals, unchanged Hellinger fit."""

from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from numba import njit
import frozen as f
from noise_tree import fit
from routines import budgets, select, margins, local

ROOT = Path(__file__).resolve().parent
MODELS = ("hyper", "multi")


def spec(m, d):
    return tuple(f.atom(d)) if m == "FULL" else tuple(map(int, m.split(".")))


def complete(s, d):
    rem = (1 << d) - 1 - sum(s)
    return tuple(sorted((*s, rem))) if rem else tuple(sorted(s))


def encode(s, d):
    return "FULL" if s == tuple(f.atom(d)) else ".".join(map(str, s))


def show(s, d):
    return " | ".join("+".join(str(j + 1) for j in range(d) if b >> j & 1) for b in s)


def bank(x, arc):
    d = x.shape[1]
    p = x / x.sum(1, keepdims=True)
    order = np.argsort(-p.mean(0), kind="stable")
    out = {}

    def add(s, tag):
        m = encode(complete(s, d), d)
        out.setdefault(m, set()).add(tag)

    for t in arc.itertuples():
        add(spec(t.mask, d), t.methods)
    for r in budgets(d):
        for ind, src in [
            (order, "mass_now"),
            (np.argsort(-p.var(0), kind="stable"), "variance_now"),
        ]:
            add(tuple(1 << int(j) for j in ind[:r]), src)
    for a, b in combinations(order[-4:], 2):
        add(tuple(1 << j for j in range(d) if j not in (a, b)), "pair_now")
    return out


@njit(cache=True)
def contraction(raw, n, idx):
    peak = 0.0
    for i in range(len(n)):
        for j in range(i):
            v = 0
            for k in range(raw.shape[1]):
                term = abs(raw[i, k] * n[j] - raw[j, k] * n[i])
                v += term if k < idx else -term
            peak = max(peak, v / (2 * n[i] * n[j]))
    return peak


def loss(x, s):
    # Cancel unchanged singleton terms in D-W.
    d = x.shape[1]
    b = [a for a in s if a & (a - 1)]
    if not b:
        return 0.0
    ids = [j for j in range(d) if sum(b) >> j & 1]
    return contraction(np.column_stack([x[:, ids], f.counts(x, b)]), x.sum(1), len(ids))


def votes(x, s):
    z = f.counts(x, s)
    assert np.array_equal(z.sum(1), x.sum(1))
    return z


def stats(D, y, detail=False):
    k = y.max() + 1
    sz = np.bincount(y)
    assert len(y) == len(D) and min(sz) > 0
    if not detail:
        return f.measure(D, y)
    fold = np.random.default_rng(97831).permutation(len(y)) % 8
    q = np.full(k, np.nan)
    u = q.copy()
    pool = []
    for h in range(k):
        if sz[h] < 2:
            continue
        v, b = f.distances(D, np.flatnonzero(y == h), fold)
        q[h] = np.quantile(v, 0.95)
        pool.append(v)
        if q[h] > 0.20 + 1e-12:
            continue
        jk = []
        for j in range(8):
            w = v[b & (1 << j) == 0]
            if not len(w):
                break
            jk.append(np.quantile(w, 0.95))
        if len(jk) == 8:
            u[h] = q[h] + f.critical(k) * np.std(jk)
    med = margins(D, y)
    sil, U = f.local_scores(D, y) if k >= 2 else (np.nan, np.nan)
    cover = {f"c{a}": np.mean(u[y] <= a / 100 + 1e-12) for a in (10, 15, 20)}
    return (
        dict(
            k=k,
            sizes=" ".join(map(str, sz)),
            q=np.quantile(np.concatenate(pool), 0.95),
            worst=np.nanmax(q),
            bigq=q[sz.argmax()],
            sil=sil,
            unjustified=U,
            margin=np.median(med[np.isfinite(med)])
            if np.isfinite(med).any()
            else np.nan,
            **cover,
        ),
        med,
        u[y] <= 0.1 + 1e-12,
    )


def select_tree(i, x, names, arc, D, idx):
    d = x.shape[1]
    pool = bank(x, arc)
    train = [
        [
            f.data_draw(x, names, 1632000000 + 10000 * i + 100 * idx + 10 * h + j, m)
            for j in range(4)
        ]
        for h, m in enumerate(MODELS)
    ]
    rows = []
    labs = {}
    for mask, tags in pool.items():
        s = spec(mask, d)
        if idx == 0 and mask == "FULL" and (ROOT / str(i) / "tree.npy").exists():
            y = np.load(ROOT / str(i) / "tree.npy")
        else:
            y = fit(votes(x, s))[0]
        labs[mask] = y
        k = int(y.max() + 1)
        rec = dict(
            mask=mask,
            dim=len(s) - 1,
            blocks=show(s, d),
            k=k,
            sources=";".join(sorted(tags)),
        )
        if 2 <= k <= 80:
            g = stats(D, y)
            hm = []
            for draws in train:
                ar = []
                for raw in draws:
                    z = fit(votes(raw, s))[0]
                    ar.append(f.overlap(y, z)[0] if z.max() else 0.0)
                hm.append(np.mean(ar))
            rec.update(
                **g, loss=loss(x, s), trainH=hm[0], trainM=hm[1], stability=min(hm)
            )
        rows.append(rec)
    df = pd.DataFrame(rows)
    ok = df[df.k.between(2, 80)]
    if ok.empty:
        return df, labs, {"auto": "FULL", "compact": "FULL"}
    curves, decision = select(ok)

    def pick(tab):
        return tab[tab.winner]["mask"].iloc[0]

    auto = pick(decision)
    red = ok[ok["mask"] != "FULL"]
    compact = pick(select(red)[1]) if len(red) else "FULL"
    ids = dict(auto=auto, compact=compact)
    full = df.iloc[0]
    assert full["mask"] == "FULL"
    if 2 <= full.k <= 80:
        signal = red[
            (red.q <= full.q - 0.01 + 1e-12)
            | (red.worst <= full.worst - 0.01 + 1e-12)
            | (red.c10 >= full.c10 + 0.05 - 1e-12)
        ]
        if len(signal):
            ids["signal"] = pick(select(signal)[1])
    df["budget"] = df["mask"].isin(decision["mask"])
    df["selected"] = df["mask"] == auto
    df["role"] = df["mask"].map(
        lambda a: ",".join(key for key, m in ids.items() if m == a)
    )
    return df, labs, ids


def inputs(i):
    path = ROOT / str(i)
    data = pd.read_csv(path / "input.csv")
    x = data.iloc[:, 2:].to_numpy()
    names = list(data.columns[2:])
    arc = pd.read_csv(path / "archive.csv", dtype={"mask": str})
    return path, x, names, arc


def native(i):
    path, x, names, arc = inputs(i)
    D = f.exact_matrix(x, f.atom(x.shape[1]))
    df, labs, ids = select_tree(i, x, names, arc, D, 0)
    df.to_csv(path / "bank.csv", index=False)
    np.savez_compressed(path / "native.npz", **labs)
    print(ids, flush=True)
    print(
        df[
            [
                "dim",
                "k",
                "q",
                "worst",
                "c10",
                "sil",
                "unjustified",
                "trainH",
                "trainM",
                "role",
            ]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    return df, labs, ids, D


def roles(df):
    auto = df.loc[df.selected, "mask"].iloc[0]
    sub = df[(df.k == df.k.iloc[0]) & (df["mask"] != "FULL")]
    order = {"full": "FULL", "reselect": auto, "fixed": auto}
    if len(df[df.role.fillna("").str.contains("signal")]):
        order["signal_fixed"] = df[df.role.fillna("").str.contains("signal")][
            "mask"
        ].iloc[0]
    if len(sub):
        k = select(sub)[1]
        order["equal_native"] = k[k.winner]["mask"].iloc[0]
    return order


def trial(i, h, j):
    path, x, names, arc = inputs(i)
    dest = path / f"pair_{h}{j}.npz"
    if dest.exists():
        return
    df = pd.read_csv(path / "bank.csv")
    ids = roles(df)
    fresh = "signal_fixed" in ids
    seed = (
        1636000000 + 10000 * i + 10 * h + j
        if fresh
        else 962070000 + 1000 * i + 100000 * h + 4 + j
    )
    raw = f.data_draw(x, names, seed, MODELS[h])
    D = f.exact_matrix(raw, f.atom(raw.shape[1]))
    if fresh:
        bank1, labs, selected = select_tree(i, raw, names, arc, D, 1 + 4 * h + j)
        ids["reselect"] = selected["auto"]
        if "signal" in selected:
            ids["signal_rule"] = selected["signal"]
        else:
            ids["signal_rule"] = "FULL"
    else:
        labs = {}
        del ids["reselect"]
    rec = []
    merged = {}
    with np.load(path / "native.npz") as parent:
        for arm, mask in ids.items():
            s = spec(mask, x.shape[1])
            if mask not in labs:
                labs[mask] = fit(votes(raw, s))[0]
            y = labs[mask]
            if mask not in merged:
                merged[mask] = stats(D, y, True)[0]
            ref = roles(df).get(arm, roles(df).get("signal_fixed"))
            ar, J, _ = f.chance(parent[ref], y, 114500 + j)
            rec.append(
                dict(
                    arm=arm,
                    model=MODELS[h],
                    rep=j,
                    seed=seed,
                    mask=mask,
                    dim=len(s) - 1,
                    ari=ar,
                    J=J.mean(),
                    **merged[mask],
                )
            )
    pd.DataFrame(rec).to_csv(dest.with_suffix(".csv"), index=False)
    np.savez_compressed(dest, **{a: labs[v] for a, v in ids.items()})
    print(h, j, ids.get("reselect"), flush=True)


def launch(i=7):
    from concurrent.futures import ProcessPoolExecutor

    if not (ROOT / str(i) / "bank.csv").exists():
        native(i)
    with ProcessPoolExecutor(2) as ex:
        for job in [ex.submit(trial, i, h, j) for h in range(2) for j in range(4)]:
            job.result()


if __name__ == "__main__":
    launch()
