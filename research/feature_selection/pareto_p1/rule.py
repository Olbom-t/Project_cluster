"""Pareto coordinates and non-compensatory transition safeguards for P1-D."""

from pathlib import Path
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent
S1 = HERE.parent / "symmetric_s1"
sys.path.insert(0, str(S1))
from symmetric_rule import Space, TOL

SMALL = np.array([0.01, 0.02, 0.02])
OBJECTIVES = ["q", "fraction", "maximum", "concentration"]


def groups(z, harm):
    size = np.bincount(z)
    lost = np.bincount(z[harm], minlength=len(size))
    return [(g, int(n), int(lost[g])) for g, n in enumerate(size) if n]


def pareto(points):
    """Return all undominated indices and one strict dominator per dominated row."""
    a = points[OBJECTIVES].to_numpy().round(12)
    out = []
    for v in a:
        dom = np.flatnonzero((a <= v).all(axis=1) & (a < v).any(axis=1))
        out.append(points.iloc[dom[0]]["mask"] if len(dom) else "")
    return out


class P1Space(Space):
    def describe(self, W, z):
        x = super().describe(W, z)
        loss = x["local"].copy()
        loss[:, 0] = np.maximum(0, loss[:, 0] - self.nearest)
        x["excess_loss"] = loss
        sizes = np.bincount(z)
        x["parts"] = [
            (
                int(ix[0]),
                len(ix),
                bool(np.all(z[ix] == z[ix[0]]) and sizes[z[ix[0]]] == len(ix)),
            )
            for ix in self.islands
        ]
        return x

    def compare(self, challenger, competitor):
        r = super().compare(challenger, competitor)
        previous = set(r["failed"].split(",")) - {"", "local", "local_gain", "islands"}
        d = challenger["excess_loss"] - competitor["excess_loss"]
        harm = (d > SMALL + TOL).any(axis=1)
        severity = d.max(axis=1).clip(min=0)
        n = len(d)
        sides = {
            k: groups(v["z"], harm)
            for k, v in [("from", competitor), ("to", challenger)]
        }
        both = sides["from"] + sides["to"]
        gmax = max(h / size for _, size, h in both)
        rare = sum(size > 1 and not kept for _, size, kept in challenger["parts"])
        damaged_singles = sum(
            size == 1 and not kept for _, size, kept in challenger["parts"]
        )
        isolated = self.nearest > 0.10 + TOL
        severe = severity > 0.05 + TOL
        checks = dict(
            hard=not severe.any(),
            population=20 * int(harm.sum()) <= n,
            group=all(10 * h <= size for _, size, h in both),
            isolate=not harm[isolated].any(),
            replicated=rare == 0,
            gain_local=bool((d < -SMALL - TOL).any()),
        )
        failures = previous | {k for k, v in checks.items() if not v}
        r.update(
            s1_native=r["native"],
            native=not failures,
            failed=",".join(sorted(failures)),
            n=n,
            harmed=int(harm.sum()),
            fraction=harm.mean(),
            maximum=severity.max(),
            concentration=gmax,
            severe=int(severe.sum()),
            isolated_harms=int(harm[isolated].sum()),
            replicated_lost=rare,
            singleton_joined=damaged_singles,
            max_E=d[:, 0].max().clip(min=0),
            max_A=d[:, 1].max().clip(min=0),
            max_U=d[:, 2].max().clip(min=0),
            line_index=int(np.argmax(severity)),
            group_counts=json.dumps(sides),
            parts=json.dumps(challenger["parts"]),
            ref_parts=json.dumps(competitor["parts"]),
        )
        return r
