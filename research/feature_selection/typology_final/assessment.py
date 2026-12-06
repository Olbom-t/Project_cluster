"""Apply the preregistered gates once to paired data, without fitting any new parameters."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
DUMA = {3, 5, 7, 14, 17}
ORIENT = {
    "q": -1,
    "c10": 1,
    "sil": 1,
    "unjustified": -1,
    "worst": -1,
    "ari": 1,
    "weak": -1,
}
GAIN = {"q": 0.01, "c10": 0.05, "ari": 0.05}


def eps(v):
    return min(0.01, 0.1 * max(v, 0.05))


def assess(native, draws, arm, ref):
    a, b = native.loc[arm], native.loc[ref]
    native_fails = []
    slack = {f: (eps(b[f]) if f in ("q", "worst") else 0.02) for f in ORIENT}
    for f in ORIENT:
        if f in a and ORIENT[f] * (a[f] - b[f]) < -slack[f] - 1e-12:
            native_fails.append(f)
    if a.k > b.k:
        native_fails.append("k")
    intervals = []
    failed = []
    mean_harm = []
    wins = set(GAIN)
    for model, g in draws.groupby("model"):
        x, y = (g[g.arm == m].set_index("rep").sort_index() for m in (arm, ref))
        assert np.array_equal(x.index, np.arange(4, 16)) and x.index.equals(y.index)
        modelwins = set()
        for f, sign in ORIENT.items():
            delta = (x[f] - y[f]) * sign
            assert np.isfinite(delta).all()
            mean = delta.mean()
            se = delta.std(ddof=1) / np.sqrt(len(delta))
            lower = mean - t.ppf(0.95, 11) * se
            gain_lower = mean - t.ppf(1 - 0.05 / len(GAIN), 11) * se
            if lower < -slack[f] - 1e-12:
                failed.append(model + "_" + f)
            if mean < -slack[f] - 1e-12:
                mean_harm.append(model + "_" + f)
            if f in GAIN and mean + 1e-12 >= GAIN[f] and gain_lower > 0:
                modelwins.add(f)
            intervals.append(
                dict(
                    arm=arm,
                    reference=ref,
                    model=model,
                    metric=f,
                    gain=mean,
                    lower=lower,
                    gain_lower=gain_lower,
                    tolerance=slack[f],
                )
            )
        if x.k.mean() > y.k.mean() + 1e-12:
            failed.append(model + "_k")
            mean_harm.append(model + "_k")
        wins &= modelwins
    ni = not (failed or native_fails)
    return dict(
        arm=arm,
        reference=ref,
        NI=ni,
        passes=bool(ni and wins),
        gain_targets=",".join(sorted(wins)),
        native_failures=",".join(native_fails),
        model_failures=",".join(failed),
        mean_harm=",".join(mean_harm),
    ), intervals


def collect():
    files = sorted(
        p for p in (HERE / "results").iterdir() if (p / "replays.csv").exists()
    )
    assert len(files) == 10
    stacks = {}
    summary = []
    gates = []
    intervals = []
    for path in files:
        i = int(path.name)
        for f in path.glob("*.csv"):
            v = pd.read_csv(f, dtype={"features": str, "active": str}).assign(id=i)
            stacks.setdefault(f.stem, []).append(v)
        n = stacks["native"][-1].set_index("arm")
        r = stacks["replays"][-1]
        for arm in n.index:
            a = n.loc[arm]
            d = r[r.arm == arm]
            s = dict(
                id=i,
                election="Дума" if i in DUMA else "Президент",
                arm=arm,
                **a.drop("id").to_dict(),
                active_n=len(str(a.active).split(","))
                if pd.notna(a.active)
                else np.nan,
                same_k=(d.k == a.k).mean(),
                same_features=(d.features == a.features).mean()
                if arm != "control"
                else 1,
                same_active=(d.active == a.active).mean()
                if arm != "control"
                else np.nan,
            )
            for m, g in d.groupby("model"):
                for f in (
                    "ari",
                    "weak",
                    "J",
                    "q",
                    "c10",
                    "sil",
                    "worst",
                    "unjustified",
                    "k",
                ):
                    s[m + "_" + f] = g[f].mean()
            summary.append(s)
        contrasts = [("joint", "control")]
        if i in DUMA:
            contrasts += [
                ("joint", "tree_full"),
                ("informed", "tree_full"),
                ("informed", "mass"),
                ("informed", "variance"),
                ("mass", "tree_full"),
                ("variance", "tree_full"),
            ]
        for a, b in contrasts:
            row, iv = assess(n, r, a, b)
            gates.append(dict(id=i, **row))
            intervals.extend(dict(id=i, **z) for z in iv)
    out = {k: pd.concat(a, ignore_index=True) for k, a in stacks.items()}
    out.update(
        summary=pd.DataFrame(summary),
        decisions=pd.DataFrame(gates),
        intervals=pd.DataFrame(intervals),
    )
    policy = {}
    gate = out["decisions"].query("arm=='joint' and reference=='control'")
    for election, part in [
        ("president", gate[~gate.id.isin(DUMA)]),
        ("duma", gate[gate.id.isin(DUMA)]),
    ]:
        assert len(part) == 5
        use = part.passes.sum() >= 3 and (part.mean_harm == "").all()
        policy[election] = dict(
            primary="joint" if use else "control",
            passed=int(part.passes.sum()),
            total=5,
            files_with_mean_harm=int(part.mean_harm.ne("").sum()),
        )
    return out, policy


if __name__ == "__main__":
    out, policy = collect()
    (HERE / "deployment.json").write_text(json.dumps(policy, indent=2) + "\n")
    tab = HERE / "tables"
    tab.mkdir(exist_ok=True)
    for k, data in out.items():
        data.to_csv(tab / (k + ".csv"), index=False)
    print(policy)
