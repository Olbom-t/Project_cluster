"""One paired comparison on the previously used streams, reusing cached controls."""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from median_partition import anchored_partition, partition

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "cm1_sufficient"))
from outcomes import old
from structure12 import chance
from expand import assignments, margins

sys.path.insert(0, str(AREA / "local_feature_tv"))
from local import ancestry, shape
from common_fs import load, real_dir

OUT = HERE / "results"
IDS = (2, 3, 5, 6, 7, 10, 14, 16, 17, 19)
archives = (
    pd.read_csv(AREA / "target_tv/tables/Повторы по режимам.csv")
    .query("mode=='joint'")
    .set_index(["file", "model", "rep"])
)


def geometry(F, y):
    # The frozen metrics need only within-cluster pairs. Factor their sort by group.
    k = len(np.unique(y))
    assert np.array_equal(np.unique(y), np.arange(k))
    us = []
    vs = []
    for h in range(k):
        ix = np.flatnonzero(y == h)
        a, b = np.triu_indices(len(ix), 1)
        us.append(ix[a])
        vs.append(ix[b])
    a, b = np.concatenate(us), np.concatenate(vs)
    v = F[a, b]
    ix = np.argsort(v, kind="stable")
    fold = np.random.default_rng(97831).permutation(len(F)) % 8
    g = old.geometry((v[ix], a[ix], b[ix], fold), y, k, True)
    g["sil"] = old.silhouette(F, y, k)
    return g


def fields(g):
    return {
        f: g[f] for f in ["median", "q90", "q", "c10", "sil", "big", "bigq", "worst"]
    }


def profile(c):
    return c / c.sum(axis=1, keepdims=True)


def native(i, c, raw, ids, f, base, anchored):
    r = pd.read_csv(base / f"decisions/{i:02}.csv").query("mode=='default'").iloc[0]
    labels = pd.read_csv(base / f"labels/{i:02}.csv")
    assert np.array_equal(f.source_line, labels.source_line)
    y = labels.full.to_numpy() - 1
    F = old.exact_matrix(c, old.atom(len(ids)))
    z, it, converged = (
        anchored_partition(profile(raw), F, y, margins(F, y))
        if anchored
        else partition(profile(raw), int(r.k))
    )
    b = geometry(F, y)
    g = geometry(F, z)
    np.testing.assert_allclose(
        [r[k] for k in fields(b)], list(fields(b).values()), atol=1e-10
    )
    mb = margins(F, y)
    mz = margins(F, z)
    bad, rescued = assignments(F, F, y, z, mb)
    eligible = joined = 0
    for j in np.flatnonzero(mb > 0.02 + 1e-12):
        at = (mb[:j] > 0.02 + 1e-12) & (y[:j] != y[j]) & (F[j, :j] > 0.1 + 1e-12)
        eligible += at.sum()
        joined += np.sum(at & (z[:j] == z[j]))
    row = dict(
        id=i,
        n=len(c),
        d=len(ids),
        alg=r.alg,
        k=int(r.k),
        iterations=it,
        converged=converged,
        **fields(g),
        **{"base_" + k: v for k, v in fields(b).items()},
        shape=shape(g, b),
        residue=ancestry(y, z, b, g),
        individual_flags=bad,
        unrepaired=bad - len(rescued),
        protected_pairs=eligible,
        newly_together=joined,
        margin_nonpositive=(mz <= 0).mean(),
        base_margin_nonpositive=(mb <= 0).mean(),
    )
    labels["candidate"] = z + 1
    labels["margin_full"] = mb
    labels["margin_candidate"] = mz
    labels.to_csv(OUT / f"labels_{i}.csv", index=False)
    return row, y, z


def run(job):
    global OUT
    i, anchored = job
    OUT = HERE / ("anchored" if anchored else "results")
    OUT.mkdir(exist_ok=True)
    start = time.monotonic()
    f, raw, ids, _, _ = load(i)
    c, order = old.canonical(raw, ids)
    base = real_dir(i)
    row, y, z = native(i, c, raw, ids, f, base, anchored)
    work = []
    for m in ["hyper", "multi"]:
        for j in range(16):
            ref = pd.read_csv(base / f"outer/{i:02}_{m}_{j:02}.csv").set_index("mode")
            b = ref.loc["joint"]
            fixed = ref.loc["fixed"]
            arc = archives.loc[(i, m, j)]
            assert np.isclose(arc.base_ari, b.ari) and np.isclose(arc.base_peer, b.peer)
            x = old.draw(c, 8121000 + i * 1000 + j + 100000 * (m == "multi"), m)
            F = old.exact_matrix(x, old.atom(x.shape[1]))
            view = profile(x[:, np.argsort(order)])
            if anchored:
                yy = old.fit(F, (b.alg, int(b.k)))[0]
                control_ari = old.overlap(y, yy)[0]
                np.testing.assert_allclose(control_ari, b.ari, atol=1e-10)
                zz, it, ok = anchored_partition(view, F, yy, margins(F, yy))
            else:
                zz, it, ok = partition(view, int(b.k))
            g = geometry(F, zz)
            ari, peer, _ = chance(z, zz, 91000 + j)
            val = dict(
                id=i,
                model=m,
                rep=j,
                k=int(b.k),
                base_alg=b.alg,
                ari=ari,
                J=peer.mean(),
                weak=(peer < 0.5).mean(),
                base_ari=b.ari,
                base_J=b.peer,
                base_weak=b.weak,
                fixed_base_ari=fixed.ari,
                fixed_base_weak=fixed.weak,
                base_q=arc.base_q,
                base_c10=arc.base_c10,
                **fields(g),
                iterations=it,
                converged=ok,
            )
            work.append(val)
    row["seconds"] = time.monotonic() - start
    pd.DataFrame(work).to_csv(OUT / f"repeat_{i}.csv", index=False)
    pd.DataFrame([row]).to_csv(OUT / f"native_{i}.csv", index=False)
    print(i, round(row["seconds"], 1), flush=True)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        anchored = "--anchored" in sys.argv
        ids = [int(i) for i in sys.argv[1:] if i != "--anchored"] or IDS
        list(pool.map(run, [(i, anchored) for i in ids]))
