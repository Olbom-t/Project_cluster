"""External confirmation is conditional on a native nomination on the complete layer."""

import json
import sqlite3
import sys
import pandas as pd
import numpy as np
from sweep import HERE, IDS, Draw, old, GRID, read, confirm, impossible, extra_refusal
from complete import exact_pairs
from near_search import near, compose, name
from outcomes import chance
from publish_decisions import external_verdict
import outcomes


def all_admissible(dr):
    x = np.ascontiguousarray(dr.c[:, np.argsort(dr.order)])
    core = np.flatnonzero(dr.core_margin > 0.02 + 1e-12)
    full = exact_pairs(x, x.sum(1), dr.y, dr.F, core)
    limits = [
        dr.geometry[1][k] + old.v.eps(dr.geometry[1][k]) + 1e-12
        for k in ("bigq", "worst")
    ]
    for fam, merges, omit in near():
        a, b = [j for j in range(14) if (merges[0] if merges else omit) >> j & 1]
        op = (omit.bit_length() if omit else 0) if merges else 15
        if full[a, b, op, 0] >= 0:
            continue
        mask = name(compose(merges, omit))
        W = old.exact_matrix(dr.c, dr.local(mask))
        for _, (z, _) in old.v.fit_grid(W, GRID):
            u, _, _ = impossible(dr.F, dr.y, z, core)
            if u < 0 and extra_refusal(dr, W, z, limits) is None:
                dr.assess(mask)
                break
    configs = {
        dr.local(s): ((dr.rows[s]["alg"], int(dr.rows[s]["k"])), dr.reduced_labels(s))
        for s in dr.pending
    }
    if configs:
        for s, row in confirm(dr.c, dr.cfg, dr.y, configs, dr.mult).items():
            dr.rows[old.name(old.remap(s, dr.order))].update(row)
    return [s for s, r in dr.rows.items() if r["accepted"]]


def run(i):
    folder = HERE / "results" / str(i)
    with sqlite3.connect(folder / "native.sqlite") as db:
        native = {
            s: json.loads(ev)
            for s, ev in db.execute(
                "select mask,evidence from verdict where mode='adaptive'"
            )
            if json.loads(ev)["accepted"]
        }
        assert (
            db.execute("select count(*) from verdict").fetchone()[0]
            == {3: 973, 5: 1048, 7: 1029, 14: 1045, 17: 1005}[i]
        )
    if not native:
        return
    outcomes.OUT = HERE / "results" / "history_cache"
    original = Draw(i, "native")
    reference = {
        s: old.fit(
            old.exact_matrix(original.c, original.local(s)), (r["alg"], int(r["k"]))
        )[0]
        for s, r in native.items()
    }
    draws = []
    for model in ["hyper", "multi"]:
        for j in range(16):
            path = folder / f"replay_{model}_{j:02}.csv"
            if path.exists():
                draws.extend(read(path).to_dict("records"))
                continue
            dr = Draw(i, f"{model}_{j:02}")
            positive = all_admissible(dr)
            winner = (
                min(
                    positive,
                    key=lambda s: (dr.rows[s]["dim"], dr.rows[s]["q"], dr.local(s)),
                )
                if positive
                else None
            )
            z = dr.reduced_labels(winner) if winner else dr.y
            rr = dr.rows[winner] if winner else dr.base
            ab, pb, _ = chance(original.y, dr.y, 91000 + j)
            block = []
            for s, y in reference.items():
                ar, p, _ = chance(y, z, 91000 + j)
                r = dict(
                    mask=s,
                    model=model,
                    rep=j,
                    reduced=bool(winner),
                    selected=winner or dr.base["mask"],
                    same=winner == s,
                    in_pool=s in positive,
                    ARI=ar,
                    delta_ARI=ar - ab,
                    delta_J=p.mean() - pb.mean(),
                    gain_Q=dr.base.q - rr["q"],
                    gain_C=rr["c10"] - dr.base.c10,
                )
                for k in ("q", "c10", "sil", "bigq", "worst"):
                    v = dr.base.get(k, np.nan)
                    if pd.isna(v):
                        v = dr.geometry[1][k]
                    w = rr[k] if winner else v
                    r["slack_" + k] = (
                        w - v + 0.02 if k in ("c10", "sil") else old.v.eps(v) - (w - v)
                    )
                block.append(r)
            pd.DataFrame(block).to_csv(path, index=False)
            draws.extend(block)
    table = pd.DataFrame(draws)
    results = []
    for s, row in native.items():
        subset = table[table["mask"] == s]
        verdict = external_verdict(pd.Series(dict(row, reduced=True)), subset)
        results.append(
            dict(
                mask=s,
                confirmed=verdict != "полный профиль",
                process_outcome=verdict,
                exact_reselected=int(subset.same.sum()),
                repetitions=32,
            )
        )
    pd.DataFrame(results).to_csv(folder / "external.csv", index=False)


if __name__ == "__main__":
    for i in list(map(int, sys.argv[1:])) or IDS:
        run(i)
