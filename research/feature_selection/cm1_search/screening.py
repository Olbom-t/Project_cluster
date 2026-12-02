"""Recheck old certificates and selectively fit old undecided compositions."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cm1_sufficient"))
from outcomes import Draw, old, read, ext, dimension, confirm

IDS = (3, 5, 7, 14, 17)
OUT = HERE / "results"
D = 14
ALL = 2**D - 1


def groups(mask):
    return tuple(map(int, str(mask).split(".")))


def name(s):
    return ".".join(map(str, sorted(s)))


@njit(cache=True)
def exact_guard(x, totals, labels, full, retained):
    # Iteration is restricted to the protected core before entry.
    for i in range(len(x)):
        for j in range(i):
            if labels[i] == labels[j] or full[i, j] <= 0.10 + 1e-12:
                continue
            den = totals[i] * totals[j]
            num = 0
            for b in range(retained.shape[1]):
                num += abs(retained[i, b] * totals[j] - retained[j, b] * totals[i])
                if 25 * num > den:
                    break
            if 25 * num <= den:
                return i, j
    return -1, -1


def prepare(i):
    path = OUT / str(i)
    path.mkdir(parents=True, exist_ok=True)
    dr = Draw(i, "native")
    x = np.ascontiguousarray(dr.c[:, np.argsort(dr.order)])
    n = x.sum(axis=1)
    core = np.flatnonzero(dr.core_margin > 0.02 + 1e-12)
    assert (
        int(n.max()) ** 2 < 20_000_000_000
    )  # 1/(50*N_i*N_j) exceeds the frozen tolerance.
    full = dr.F[np.ix_(core, core)]
    lines = dr.f.source_line.to_numpy()
    idx = {int(v): j for j, v in enumerate(lines)}
    arcs = read(ext.OUT / str(i) / "coverage.csv")
    fits = read(HERE.parent / "cm1_sufficient/results" / str(i) / "native_masks.csv")
    fitted = set(fits.loc[fits.failures != "protected_pair", "mask"])
    cert = {}

    def add(mask, a, b, origin):
        z = x[a] * n[b] - x[b] * n[a]
        assert (
            a in core and b in core and dr.y[a] != dr.y[b] and dr.F[a, b] > 0.1 + 1e-12
        )
        val = sum(abs(sum(z[j] for j in range(D) if h >> j & 1)) for h in groups(mask))
        assert 25 * val <= n[a] * n[b]
        cert[mask] = (int(lines[a]), int(lines[b]), origin)

    for arc, status in [
        (arcs[arcs.status.isin(["witness", "descendant"])], "archive"),
        (fits[fits.failures == "protected_pair"], "archive"),
    ]:
        for r in arc.itertuples():
            add(r.mask, idx[int(r.line_i)], idx[int(r.line_j)], status)
    pairs0 = {v[:2] for v in cert.values()}
    budget = arcs[arcs.status == "budget"].copy()
    surv = []
    for r in budget.itertuples():
        if r.mask in cert or r.mask in fitted:
            continue
        keep = old.counts(x[core], groups(r.mask))
        # Largest spread first speeds up early exit, without changing the sum.
        order = np.argsort(-np.ptp(keep / n[core, None], axis=0))
        a, b = exact_guard(
            x[core], n[core], dr.y[core], full, np.ascontiguousarray(keep[:, order])
        )
        if a >= 0:
            add(r.mask, core[a], core[b], "bank")
        else:
            surv.append(r.mask)
    pd.DataFrame(
        [(s, *v) for s, v in cert.items()],
        columns=["mask", "line_i", "line_j", "origin"],
    ).to_csv(path / "cones.csv", index=False)
    budget[budget["mask"].isin(surv)].to_csv(path / "bank_survivors.csv", index=False)
    pairs = sorted({v[:2] for v in cert.values()})
    with (path / "pairs.txt").open("w") as f:
        for a, b in pairs:
            u, v = idx[a], idx[b]
            print(a, b, n[u] * n[v], *(x[u] * n[v] - x[v] * n[u]), file=f)
    # First cover all wide historical constraints, then follow mass order.
    primary = set()
    for s, v in cert.items():
        if v[2] == "archive" and dimension(groups(s), D) >= 6:
            for h in (*groups(s), (ALL ^ sum(groups(s))) | (1 << D)):
                if h.bit_count() > 1:
                    primary.update(j for j in range(D) if h >> j & 1)
    mass_order = list(map(int, np.argsort(-(x / n[:, None]).mean(0), kind="stable")))
    order = [j for j in mass_order if j in primary] + [
        j for j in mass_order if j not in primary
    ]
    assert len(primary) <= 8
    meta = dict(
        id=i,
        n=len(n),
        names=list(dr.names),
        order=order,
        ncore=len(core),
        archive_pairs=len(pairs0),
        panel_pairs=len(pairs),
        hist_budget=len(budget),
        eligible=len(surv),
        base_q=dr.base.q,
        base_c10=dr.base.c10,
    )
    (path / "input.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(meta, flush=True)
    return dr


def fit(i):
    path = OUT / str(i)
    dr = Draw(i, "native")
    df = read(path / "bank_survivors.csv")
    one = read(path / "one_open.csv")
    choices = (
        list(one["mask"][:1])
        if len(one)
        else list(
            df.sort_values(["dim", "panel_lost", "panel_drop", "mask"])["mask"][:1]
        )
    )
    choices += list(
        df[~df["mask"].isin(choices)].sort_values(
            ["panel_lost", "panel_drop", "dim", "mask"]
        )["mask"][:1]
    )
    evaluate_choices(dr, choices, path / "new_fits.csv")


def evaluate_choices(dr, choices, dest):
    for mask in choices:
        dr.assess(mask)
    configs = {
        dr.local(s): ((dr.rows[s]["alg"], int(dr.rows[s]["k"])), dr.reduced_labels(s))
        for s in dr.pending
    }
    if configs:
        for s, row in confirm(dr.c, dr.cfg, dr.y, configs, dr.mult).items():
            dr.rows[old.name(old.remap(s, dr.order))].update(row)
    pd.DataFrame(dr.rows.values()).to_csv(dest, index=False)
    print(
        dr.i,
        [(s, r.get("failures"), r.get("accepted")) for s, r in dr.rows.items()],
        flush=True,
    )


if __name__ == "__main__":
    for i in list(map(int, sys.argv[2:])) or IDS:
        if sys.argv[1] == "global":
            path = OUT / str(i)
            choices = list(read(path / "refined_candidates.csv")["mask"])
            if choices:
                evaluate_choices(Draw(i, "native"), choices, path / "global_fits.csv")
        elif sys.argv[1] == "prepare":
            prepare(i)
        elif sys.argv[1] == "fit":
            fit(i)
        else:
            raise ValueError(sys.argv[1])
