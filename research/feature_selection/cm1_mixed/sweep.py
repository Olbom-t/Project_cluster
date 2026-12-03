"""Close exactly the outstanding masks. Each SQLite transaction is one complete mask."""

from pathlib import Path
import sys
import json
import sqlite3
import time
import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "cm1_near"))
from complete import extra_refusal
from near_search import Draw, old, GRID, impossible, read, groups, confirm, IDS


@njit(cache=True)
def mixed(F, x, n, a, b, c, W):
    for i in range(len(n)):
        for j in range(i):
            den = 2 * n[i] * n[j]
            s = int(np.rint(F[i, j] * den))
            za = x[i, a] * n[j] - x[j, a] * n[i]
            zb = x[i, b] * n[j] - x[j, b] * n[i]
            zc = x[i, c] * n[j] - x[j, c] * n[i]
            W[i, j] = (s - abs(za) - abs(zb) + abs(za + zb) - abs(zc)) / den
    for i in range(len(n)):
        for j in range(i):
            W[j, i] = W[i, j]


def operations(mask):
    s = groups(mask)
    merge = next(h for h in s if h.bit_count() == 2)
    a, b = [j for j in range(14) if merge >> j & 1]
    omit = 16383 ^ sum(s)
    assert omit.bit_count() == 1
    return a, b, omit.bit_length() - 1


def encode(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def run(i):
    path = HERE / "results" / str(i)
    path.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path / "native.sqlite")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS verdict(mask TEXT PRIMARY KEY,mode TEXT, evidence TEXT, seconds REAL)"
    )
    base = read(AREA / "cm1_near/results" / str(i) / "native/final.csv")
    cases = base.query("dim==12 and status=='open'")
    assert cases.family.eq("mixed").all() and cases.pair_gate.eq("pass").all()
    seen = {m for (m,) in conn.execute("SELECT mask FROM verdict")}
    dr = Draw(i, "native")
    x = np.ascontiguousarray(dr.c[:, np.argsort(dr.order)])
    n = x.sum(1)
    assert 4 * int(n.max()) ** 2 < 2**52
    core = np.flatnonzero(dr.core_margin > 0.02 + 1e-12)
    core = core[np.argsort(-dr.core_margin[core], kind="stable")]
    lines = dr.f.source_line.to_numpy()
    limits = [
        dr.geometry[1][k] + old.v.eps(dr.geometry[1][k]) + 1e-12
        for k in ("bigq", "worst")
    ]
    W = np.zeros_like(dr.F)
    first = True
    for mask in cases["mask"]:
        if mask in seen:
            continue
        t = time.monotonic()
        mixed(dr.F, x, n, *operations(mask), W)
        if first:
            assert np.array_equal(W, old.exact_matrix(dr.c, dr.local(mask)))
            first = False
        cert = []
        for (alg, k), (z, _) in old.v.fit_grid(W, GRID):
            u, m, reason = impossible(dr.F, dr.y, z, core)
            r = (
                dict(line=lines[u], margin=m, reason=reason)
                if u >= 0
                else extra_refusal(dr, W, z, limits)
            )
            if r is None:
                break
            cert.append(dict(alg=alg, k=k, **r))
        if len(cert) == 2 * len(GRID):
            mode, ev = "all_settings", cert
        else:
            dr.assess(mask)
            r = dr.rows[mask]
            if mask in dr.pending:
                s = dr.local(mask)
                cfg = {(s): ((r["alg"], int(r["k"])), dr.reduced_labels(mask))}
                r.update(confirm(dr.c, dr.cfg, dr.y, cfg, dr.mult)[s])
                dr.pending.pop(mask, None)
            mode, ev = "adaptive", r
            dr.labels.pop(mask, None)
        with conn:
            conn.execute(
                "INSERT INTO verdict VALUES(?,?,?,?)",
                (mask, mode, json.dumps(ev, default=encode), time.monotonic() - t),
            )
    assert conn.execute("SELECT count(*) FROM verdict").fetchone()[0] == len(cases)
    conn.close()


if __name__ == "__main__":
    for i in list(map(int, sys.argv[1:])) or IDS:
        run(i)
