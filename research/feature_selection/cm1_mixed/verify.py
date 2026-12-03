"""Audit the ledger and independently replay stratified and random full settings."""

import json
import sqlite3
import sys
import numpy as np
from sweep import HERE, AREA, IDS, Draw, old, read, GRID, operations, mixed
from near_search import ext
from assignment_audit import flags


def check(i):
    folder = HERE / "results" / str(i)
    before = read(AREA / "cm1_near/results" / str(i) / "native/final.csv")
    family = before.query("dim==12")
    targets = set(family.query("status=='open'")["mask"])
    assert (
        len(family) == 1274
        and len(targets) == {3: 973, 5: 1048, 7: 1029, 14: 1045, 17: 1005}[i]
    )
    with sqlite3.connect(folder / "native.sqlite") as db:
        records = {
            s: (m, json.loads(e))
            for s, m, e in db.execute("SELECT mask,mode,evidence FROM verdict")
        }
    assert set(records) == targets
    cfgs = {(a, k) for a in ("medoids", "hierarchy") for k in GRID}
    dr = Draw(i, "native")
    x = np.ascontiguousarray(dr.c[:, np.argsort(dr.order)])
    n = x.sum(1)
    F, base, original = dr.F, dr.y, dr.core_margin
    lines = {int(v): j for j, v in enumerate(dr.f.source_line)}
    rng = np.random.default_rng(88511 + i)
    chosen = set(rng.choice(sorted(targets), size=3, replace=False))
    seen = set()
    for s, (mode, ev) in records.items():
        operations(s)
        if mode == "adaptive":
            assert ev["mask"] == s and "accepted" in ev
            continue
        assert (
            mode == "all_settings"
            and len(ev) == len(cfgs)
            and {(r["alg"], r["k"]) for r in ev} == cfgs
        )
        for r in ev:
            reason = r["reason"]
            assert reason in range(6)
            if reason not in seen:
                chosen.add(s)
                seen.add(reason)
            if reason in (3, 4):
                M = r["pairs_total"]
                assert M - int(0.95 * (M - 1)) <= r["pairs_above"] <= M
            else:
                h = lines[r["line"]]
                if reason != 5:
                    assert original[h] > 0.02 + 1e-12 and r["margin"] <= 1e-12
    W = np.empty_like(F)
    np.fill_diagonal(W, 0)
    nconfig = 0
    for s in sorted(chosen):
        mixed(F, x, n, *operations(s), W)
        assert np.array_equal(W, old.exact_matrix(dr.c, dr.local(s)))
        mode, ev = records[s]
        if mode != "all_settings":
            continue
        typed = {(r["alg"], r["k"]): r for r in ev}
        for cfg, (z, _) in old.v.fit_grid(W, GRID):
            r = typed[cfg]
            why = r["reason"]
            nconfig += 1
            if why in (3, 4):
                k = "bigq" if why == 3 else "worst"
                assert np.isclose(
                    r["limit"], dr.geometry[1][k] + old.v.eps(dr.geometry[1][k]) + 1e-12
                )
                if why == 3:
                    assert r["group"] == np.argmax(np.bincount(z))
                g = np.flatnonzero(z == r["group"])
                u, v = np.triu_indices(len(g), 1)
                ds = F[g[u], g[v]]
                assert (
                    len(ds) == r["pairs_total"]
                    and (ds > r["limit"]).sum() >= r["pairs_above"]
                    and np.quantile(ds, 0.95) > r["limit"]
                )
            else:
                h = lines[r["line"]]
                a = ext.margins(F, z)
                assert np.isclose(a[h], r["margin"])
                if why == 5:
                    b = ext.margins(W, z)
                    assert flags(original, a, b)[h]
                    count, res = ext.assignments(F, W, base, z, original)
                    assert count > len(res) and h not in res
                else:
                    g = np.flatnonzero(z == z[h])
                    g = g[g != h]
                    u = np.flatnonzero(base == base[h])
                    u = u[u != h]
                    assert (
                        a[h] <= -0.02 + 1e-12
                        or len(g) < 2
                        or np.quantile(F[h, g], 0.9)
                        > np.quantile(F[h, u], 0.9) - 0.01 + 1e-12
                    )
    result = dict(
        id=i,
        masks=len(targets),
        settings_replayed=nconfig,
        matrices_replayed=len(chosen),
    )
    (folder / "verification.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    for i in list(map(int, sys.argv[1:])) or IDS:
        check(i)
