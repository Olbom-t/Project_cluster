"""Near-full search under the archived CM1.2-D acceptance rule."""

from pathlib import Path
from itertools import combinations
import sys
import time
import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "cm1_search"))
from screening import Draw, old, ext, IDS, D, groups, name, dimension, read, confirm
from structure12 import GRID
from outcomes import witness

ATOMS = tuple(1 << j for j in range(D))
FAMILIES = ("merge", "omit2", "mixed", "joint11")


def compose(merges, omitted):
    blocks = [b for b in ATOMS if not b & omitted]
    for e in merges:
        if e & omitted:
            return None
        touched = [b for b in blocks if b & e]
        blocks = [b for b in blocks if not b & e] + [sum(touched)]
    return tuple(sorted(blocks))


def near():
    for a, b in combinations(ATOMS, 2):
        yield "merge", (a | b,), 0
        yield "omit2", (), a | b
        for c in ATOMS:
            if c not in (a, b):
                yield "mixed", (a | b,), c


def protected_panel(dr):
    lines = dr.f.source_line.to_numpy()
    idx = dict(zip(lines, range(len(lines))))
    arc = np.loadtxt(
        AREA / "cm1_search/results" / str(dr.i) / "final_pairs.txt", dtype=np.int64
    )
    u, v = np.array([(idx[a], idx[b]) for a, b in arc[:, :2]]).T
    core = dr.core_margin > 0.02 + 1e-12
    good = core[u] & core[v] & (dr.y[u] != dr.y[v]) & (dr.F[u, v] > 0.10 + 1e-12)
    u, v = u[good], v[good]
    x = dr.c[:, np.argsort(dr.order)]
    totals = x.sum(1)
    delta = x[u] * totals[v, None] - x[v] * totals[u, None]
    den = totals[u] * totals[v]
    if dr.tag == "native":
        assert good.all() and np.array_equal(arc[:, 3:], delta)
    return delta, den, lines[u], lines[v]


class Ranking:
    def __init__(self, dr):
        self.dr = dr
        self.delta, self.den, self.u, self.v = protected_panel(dr)
        ix = old.panel(len(dr.c), 128)
        self.c = dr.c[ix]
        self.F = old.exact_matrix(self.c, dr.bits)
        self.y = old.fit(self.F, dr.cfg)[0]
        self.margin = ext.margins(self.F, self.y)
        self.upper = np.triu_indices(len(ix), 1)
        self.rows = {}
        self.ops = {}

    def scan(self, family, merges, omit):
        s = compose(merges, omit)
        if not s or (family == "joint11" and dimension(s, D) != 11):
            return
        mask = name(s)
        if mask in self.rows:
            return
        self.ops[mask] = (merges, omit)
        row = dict(family=family, mask=mask, dim=dimension(s, D), status="open")
        self.rows[mask] = row
        # Unchanged singletons cancel. Only the merged or omitted coordinates change.
        loss = np.zeros(len(self.den), dtype=np.int64)
        for h in s:
            if h.bit_count() > 1:
                z = self.delta[:, [j for j in range(D) if h >> j & 1]]
                loss += np.abs(z).sum(1) - np.abs(z.sum(1))
        if omit:
            loss += np.abs(self.delta[:, [j for j in range(D) if omit >> j & 1]]).sum(1)
        hit = np.flatnonzero(25 * (np.abs(self.delta).sum(1) - loss) <= self.den)
        if len(hit):
            j = hit[0]
            row.update(status="pair", line_i=self.u[j], line_j=self.v[j])
            return
        W = old.exact_matrix(self.c, self.dr.local(mask))
        z = old.fit(W, self.dr.cfg)[0]
        a, b = ext.margins(self.F, z), ext.margins(W, z)
        wrong = (
            ((self.margin > 0.02 + 1e-12) & ((a <= 1e-12) | (b <= 1e-12)))
            | ((a > 0.02 + 1e-12) & (b <= 1e-12))
            | ((b > 0.02 + 1e-12) & (a <= 1e-12))
        )
        row.update(
            irreparable=int(np.sum(wrong & (np.minimum(a, b) <= -0.02 + 1e-12))),
            wrong=int(wrong.sum()),
            pilot_ARI=old.overlap(self.y, z)[0],
            loss95=np.quantile((self.F - W)[self.upper], 0.95),
        )

    def ordered(self, family):
        rows = [
            r
            for r in self.rows.values()
            if r["family"] == family and r["status"] == "open"
        ]
        return sorted(
            rows,
            key=lambda r: (
                r["irreparable"],
                r["wrong"],
                -r["pilot_ARI"],
                r["loss95"],
                groups(r["mask"]),
            ),
        )

    def run(self):
        for f, m, o in near():
            self.scan(f, m, o)
        sources = self.ordered("merge")[:6] + self.ordered("omit2")[:6]
        for x, y in combinations(sources, 2):
            a, b = self.ops[x["mask"]], self.ops[y["mask"]]
            self.scan("joint11", a[0] + b[0], a[1] | b[1])
        return {
            f: [r["mask"] for r in self.ordered(f)[: 6 if f == "joint11" else 12]]
            for f in FAMILIES
        }


@njit(cache=True)
def impossible(F, y, z, core):
    """One protected row with nonpositive full margin and a forbidden rescue."""
    sizes = np.bincount(z)
    for i in core:
        own = z[i]
        if sizes[own] == 1:
            return i, -np.inf, 0
        sums = np.zeros(len(sizes))
        for j in range(len(z)):
            sums[z[j]] += F[i, j]
        nearest = np.inf
        for g in range(len(sizes)):
            if g != own and sizes[g]:
                nearest = min(nearest, sums[g] / sizes[g])
        m = nearest - sums[own] / (sizes[own] - 1)
        if m > 1e-12:
            continue
        if m <= -0.02 + 1e-12 or sizes[own] < 3:
            return i, m, 1
        members = np.flatnonzero(z == own)
        former = np.flatnonzero(y == y[i])
        if (
            np.quantile(F[i, members[members != i]], 0.9)
            > np.quantile(F[i, former[former != i]], 0.9) - 0.01 + 1e-12
        ):
            return i, m, 2
    return -1, 0.0, -1


def evaluate(dr, folder):
    start = time.monotonic()
    rank = Ranking(dr)
    pools = rank.run()
    hist = (
        read(AREA / "cm1_search/results/native_fits.csv").query("id==@dr.i")
        if dr.tag == "native"
        else pd.DataFrame(columns=["mask"])
    )
    cache = {r["mask"]: r for r in hist.to_dict("records")}
    core = np.flatnonzero(dr.core_margin > 0.02 + 1e-12)
    # Check strong baseline assignments first; identity and proof do not depend on order.
    core = core[np.argsort(-dr.core_margin[core], kind="stable")]
    witnesses = []
    for f, masks in pools.items():
        direct = True
        for mask in masks:
            row = rank.rows[mask]
            if mask in cache:
                r = cache[mask]
                assert not r["accepted"]
                row.update(
                    status="historical",
                    failures=r["failures"],
                    alg=r["alg"],
                    k=r["k"],
                    q=r["q"],
                    old_bad=r["old_bad"],
                    rescued=r["rescued"],
                )
                continue
            if not direct:
                W = old.exact_matrix(dr.c, dr.local(mask))
                a, b = witness(dr.F, W, dr.y, dr.core_margin > 0.02 + 1e-12)
                if a >= 0:
                    row.update(
                        status="pair_full",
                        line_i=dr.f.source_line.iloc[a],
                        line_j=dr.f.source_line.iloc[b],
                    )
                    continue
                proof = []
                for (alg, k), (z, _) in old.v.fit_grid(W, GRID):
                    u, margin, why = impossible(dr.F, dr.y, z, core)
                    if u < 0:
                        break
                    proof.append(
                        dict(
                            mask=mask,
                            alg=alg,
                            k=k,
                            line=dr.f.source_line.iloc[u],
                            margin=margin,
                            reason=why,
                        )
                    )
                del W
                if len(proof) == 2 * len(GRID):
                    witnesses.extend(proof)
                    row.update(status="all_settings", failures="individual")
                    continue
            dr.assess(mask)
            r = dr.rows[mask]
            row.update(status="adaptive")
            if r.get("failures") != "protected_pair":
                direct = False
    configs = {
        dr.local(s): ((dr.rows[s]["alg"], int(dr.rows[s]["k"])), dr.reduced_labels(s))
        for s in dr.pending
    }
    if configs:
        for s, r in confirm(dr.c, dr.cfg, dr.y, configs, dr.mult).items():
            dr.rows[old.name(old.remap(s, dr.order))].update(r)
    for s, r in dr.rows.items():
        rank.rows[s].update(r)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rank.rows.values()).to_csv(folder / "search.csv", index=False)
    pd.DataFrame(
        witnesses, columns=["mask", "alg", "k", "line", "margin", "reason"]
    ).to_csv(folder / "proofs.csv", index=False)
    winners = [s for s, r in dr.rows.items() if r["accepted"]]
    selected = (
        min(winners, key=lambda m: (dr.rows[m]["dim"], dr.rows[m]["q"], dr.local(m)))
        if winners
        else dr.base["mask"]
    )
    pd.DataFrame(
        [
            dict(
                i=dr.i,
                tag=dr.tag,
                selected=selected,
                native_reduced=bool(winners),
                seconds=time.monotonic() - start,
            )
        ]
    ).to_csv(folder / "selection.csv", index=False)
    print(
        dr.i,
        dr.tag,
        len(winners),
        pd.Series(r["status"] for r in rank.rows.values()).value_counts().to_dict(),
        flush=True,
    )
    return selected, bool(winners)


if __name__ == "__main__":
    for i in map(int, sys.argv[1:] or IDS):
        evaluate(Draw(i, "native"), HERE / "results" / str(i) / "native")
