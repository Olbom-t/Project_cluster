"""Assignment-level factorial controls and held-out representative certificates."""

import sys
import sqlite3
import json
import numpy as np
import pandas as pd
from sweep import HERE, AREA, IDS, Draw, old, read
from near_search import ext

TOL = 1e-12
TAU = 0.02 + TOL


def flags(ref, a, b):
    return (
        ((ref > TAU) & ((a <= TOL) | (b <= TOL)))
        | ((a > TAU) & (b <= TOL))
        | ((b > TAU) & (a <= TOL))
    )


def groupinfo(F, z):
    own = [np.flatnonzero(z == h) for h in range(z.max() + 1)]
    size = np.bincount(z)[z]
    q = np.full(len(z), np.nan)
    for rows in own:
        g = len(rows)
        if g < 2:
            continue
        d = F[np.ix_(rows, rows)]
        np.fill_diagonal(d, np.nan)
        # Exclude the observation itself (including when multiple rows coincide).
        v = d[~np.eye(g, dtype=bool)].reshape(g, g - 1)
        q[rows] = np.quantile(v, 0.9, axis=1)
    return own, size, q


def medcost(D, own):
    return [D[np.ix_(g, g)].sum(axis=1) for g in own]


def ties(rows, cost):
    # Include near ties conservatively in the diagnostic.
    return rows[cost <= cost.min() + TOL * max(1, len(rows))]


def rep_pass(F, W, z, own, eligible):
    if not eligible.any():
        return []
    costs = [medcost(D, own) for D in (F, W)]
    medoids = [[ties(g, c) for g, c in zip(own, cs)] for cs in costs]
    passed = []
    for i in np.flatnonzero(eligible):
        h = z[i]
        g = own[h]
        other = g != i
        ok = True
        for D, c, m in zip((F, W), costs, medoids):
            own_reps = ties(g[other], (c[h] - D[g, i])[other])
            away = np.concatenate([rr for j, rr in enumerate(m) if j != h])
            for E in (F, W):
                if E[i, away].min() - E[i, own_reps].max() <= TAU:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            passed.append(i)
    return passed


def native_rows(i):
    prev = read(AREA / "cm1_near/results/fits.csv").query("id==@i")
    yield from prev.assign(source="prior_adaptive").to_dict("records")
    sample = HERE / "results" / str(i) / "sample.csv"
    sampled = set()
    if sample.exists():
        for row in read(sample).to_dict("records"):
            sampled.add(row["mask"])
            yield row
    db = HERE / "results" / str(i) / "native.sqlite"
    if db.exists():
        with sqlite3.connect(db) as conn:
            for mask, ev in conn.execute(
                "select mask,evidence from verdict where mode='adaptive' order by mask"
            ):
                row = json.loads(ev)
                if "alg" in row and mask not in sampled:
                    yield dict(row, source="mixed_adaptive", family="mixed", id=i)


def audit(i):
    folder = HERE / "results" / str(i)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "audit.csv"
    records = read(path).to_dict("records") if path.exists() else []
    done = {r["mask"] for r in records}
    rows = [r for r in native_rows(i) if r["mask"] not in done]
    if not rows:
        return
    dr = Draw(i, "native")
    F, y, base = dr.F, dr.y, dr.core_margin
    _, sy, qy = groupinfo(F, y)
    assert not flags(base, base, base).any()
    cache = {}
    for r in rows:
        mask = r["mask"]
        cfg = (r["alg"], int(r["k"]))
        if cfg not in cache:
            y_alt = old.fit(F, cfg)[0]
            # Restore test with the same full metric twice; no compression is possible.
            n0, rest0 = ext.assignments(F, F, y, y_alt, base)
            cache[cfg] = (n0 - len(rest0), old.overlap(y, y_alt)[0])
        W = old.exact_matrix(dr.c, dr.local(mask))
        z = old.fit(W, cfg)[0]
        a = ext.margins(F, z)
        b = ext.margins(W, z)
        w0 = ext.margins(W, y)
        own, sz, qz = groupinfo(F, z)
        win = qy - qz
        count, rest = ext.assignments(F, W, y, z, base)
        raw = flags(base, a, b)
        assert count == raw.sum() == int(r["old_bad"]) and len(rest) == int(
            r["rescued"]
        )
        bad = raw.copy()
        bad[np.array(rest, dtype=int)] = False
        full_bad = (base > TAU) & (a <= TOL)
        geom = ((a > TAU) & (b <= TOL)) | ((b > TAU) & (a <= TOL))
        eligible = (
            bad
            & (a > -0.02 + TOL)
            & (b > -0.02 + TOL)
            & (sz >= 3)
            & (win >= 0.01 - TOL)
        )
        extra = rep_pass(F, W, z, own, eligible)
        both = np.bincount(
            y * (z.max() + 1) + z, minlength=(y.max() + 1) * (z.max() + 1)
        )
        shared = both[y * (z.max() + 1) + z]
        changed = (shared != sy) | (shared != sz)
        sameguard = flags(base, base, w0)
        rec = dict(
            id=i,
            source=r["source"],
            mask=mask,
            family=r["family"],
            dim=r["dim"],
            alg=cfg[0],
            k=cfg[1],
            n=len(y),
            q=r["q"],
            base_q=dr.base.q,
            qpath=r.get("qpath", False),
            failed=r["failures"],
            core=int((base > TAU).sum()),
            base_nonpositive=int((base <= TOL).sum()),
            base_single=int((sy == 1).sum()),
            wrong=count,
            rescued=len(rest),
            rejected=int(bad.sum()),
            changed=int(changed.sum()),
            struct_only=int((bad & full_bad & ~geom).sum()),
            both=int((bad & full_bad & geom).sum()),
            other=int((bad & ~(full_bad | geom)).sum()),
            geometry=int((bad & geom & ~full_bad).sum()),
            same_labels_wrong=int(sameguard.sum()),
            same_config_full_bad=cache[cfg][0],
            same_config_full_ARI=cache[cfg][1],
            q90_worse=int((bad & (win < -0.01 - TOL)).sum()),
            q90_better=int((bad & (win >= 0.01 - TOL)).sum()),
            strong_negative=int(
                (bad & (np.minimum(a, b) <= -0.02 + TOL) & (sz > 1)).sum()
            ),
            singleton=int((bad & (sz == 1)).sum()),
            admissible_changes=int(
                (changed & ~bad & (a > TAU) & (b > TAU) & (win >= 0.01 - TOL)).sum()
            ),
            eligible_extra=int(eligible.sum()),
            extra=len(extra),
            remaining=int(bad.sum()) - len(extra),
        )
        assert (
            rec["struct_only"] + rec["both"] + rec["geometry"] + rec["other"]
            == rec["rejected"]
        )
        records.append(rec)
        pd.DataFrame(records).to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    for i in list(map(int, sys.argv[1:])) or IDS:
        audit(i)
