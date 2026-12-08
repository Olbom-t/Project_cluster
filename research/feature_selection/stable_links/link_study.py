"""Evaluate the consensus-core assignment and the prespecified feature alternatives."""

import sys
import numpy as np
import pandas as pd
from ensemble import (
    HERE,
    AREA,
    OUT,
    IDS,
    load,
    old,
    chance,
    details,
    quality,
    data_draw,
)
from cores import refine
from assessment import eps
from expand import dimension


def candidates(x, archived=None):
    if x.shape[1] == 4:
        return {"links_full": "FULL"}
    if archived is None:
        return {"links_full": "FULL"}
    d = dimension(old.spec(archived), x.shape[1])
    p = x / x.sum(1, keepdims=True)
    out = {"links_full": "FULL", "archive": archived}
    for arm, score in [("mass", p.mean(0)), ("variance", p.var(0))]:
        rank = np.argsort(-score, kind="stable")[:d]
        out[arm] = old.name(tuple(sorted(1 << int(j) for j in rank)))
    return out


def feasible(a, b):
    return (
        a["q"] <= b["q"] + eps(b["q"]) + 1e-12
        and a["worst"] <= b["worst"] + eps(b["worst"]) + 1e-12
        and a["c10"] >= b["c10"] - 0.02 - 1e-12
        and a["sil"] >= b["sil"] - 0.02 - 1e-12
        and a["unjustified"] <= b["unjustified"] + 0.02 + 1e-12
        and (a["q"] <= b["q"] - 0.01 + 1e-12 or a["c10"] >= b["c10"] + 0.05 - 1e-12)
    )


def solutions(x, fit, archived=None):
    F = old.exact_matrix(x, old.atom(x.shape[1]))
    y = fit["y"].astype(int)
    cfg = str(fit["alg"]), int(fit["k"])
    ends = {}
    label_cache = {}
    score_cache = {}

    def stats(z):
        b = z.tobytes()
        if b not in score_cache:
            score_cache[b] = quality(F, z)
        return score_cache[b]

    ends["control"] = (
        y,
        {"mask": "FULL", "k": cfg[1], "alg": cfg[0], **stats(y)},
        None,
    )
    for arm, mask in candidates(x, archived).items():
        if mask not in label_cache:
            g = (
                y
                if mask == "FULL"
                else old.fit(old.exact_matrix(x, old.spec(mask)), cfg)[0]
            )
            z, core = refine(F, g, fit["members"])
            assert np.array_equal(np.unique(z), np.arange(cfg[1]))
            core["start"] = g
            counts = core["size"][core["stable"]]
            dif = g != z
            row = dict(
                mask=mask,
                k=cfg[1],
                alg=cfg[0],
                core_groups=len(counts),
                core_rows=int(core["verified"].sum()),
                core_pairs=int((counts * (counts - 1) // 2).sum()),
                moved=int(dif.sum()),
                proposed=int((core["proposals"] >= 0).sum()),
                fallback=int((~core["stable"]).sum()),
                **stats(z),
            )
            label_cache[mask] = z, row, core
        ends[arm] = label_cache[mask]
    select = (
        "archive"
        if "archive" in ends and feasible(ends["archive"][1], ends["links_full"][1])
        else "links_full"
    )
    ends["joint"] = ends[select]
    return F, ends


def study_file(i):
    if i not in IDS:
        raise ValueError("Development cohort only")
    dst = OUT / str(i)
    counts = dst / "ensemble"
    keys, x, names, *_ = load(i)
    bank = pd.read_csv(
        AREA / "dimensional_selection/tables/by_dimension.csv", dtype={"mask": str}
    )
    mask = (
        bank.query("id==@i and practical_default").iloc[0]["mask"]
        if len(names) == 14
        else None
    )
    with np.load(counts / "native.npz") as arr:
        assert np.array_equal(arr["source_line"], keys.source_line)
        F, native = solutions(x, arr, mask)
    nrows = [dict(arm=k, **v[1]) for k, v in native.items()]
    records = []
    peer = {
        arm: {m: np.zeros(len(x)) for m in ["hyper", "multi"]}
        for arm in ["joint", "control", "links_full"]
    }
    for m in ["hyper", "multi"]:
        for j in range(4, 16):
            path = counts / f"{m}_{j}.npz"
            with np.load(path) as a:
                raw = data_draw(x, names, int(a["outer"]), m)
                _, fits = solutions(raw, a, mask)
            seen = {}
            for arm, (z, r, _) in fits.items():
                y = native[arm][0]
                token = (y.tobytes(), z.tobytes())
                if token not in seen:
                    seen[token] = chance(y, z, 114500 + j)
                ari, neighbours, _group = seen[token]
                records.append(
                    dict(
                        arm=arm,
                        model=m,
                        rep=j,
                        **r,
                        ari=ari,
                        J=neighbours.mean(),
                        weak=(neighbours < 0.5).mean(),
                    )
                )
                if arm in peer:
                    peer[arm][m] += neighbours / 12
    all_groups = []
    all_profiles = []
    assignments = []
    core_tables = []
    for arm in ["control", "links_full", "joint"]:
        y, r, core = native[arm]
        tab = details(x, F, y, names, keys, peer[arm], arm)
        a = tab["assignments"]
        g = tab["groups"]
        if core is not None:
            a = a.assign(
                start=core["start"] + 1,
                core=core["verified"],
                anchor=core["locks"] & ~core["verified"],
                support=core["support"],
            )
            for h, rep in enumerate(core["representatives"]):
                ix = np.flatnonzero(core["verified"] & (y == h))
                diameter = F[np.ix_(ix, ix)].max() if len(ix) else np.nan
                if len(ix):
                    assert diameter <= 0.10 + 2e-12
                before = np.flatnonzero(core["start"] == h)
                after = np.flatnonzero(y == h)
                diam0 = F[np.ix_(before, before)].max()
                diam1 = F[np.ix_(after, after)].max()
                assert diam1 <= max(diam0, 0.10) + 2e-12
                core_tables.append(
                    dict(
                        original_diameter=diam0,
                        final_diameter=diam1,
                        arm=arm,
                        group=h + 1,
                        representative_line=keys.source_line.iloc[rep],
                        representative_uik=keys.uik.iloc[rep],
                        verified=core["stable"][h],
                        n=len(ix),
                        diameter=diameter,
                        admission_bound=core["limit"][h],
                    )
                )
        assignments.append(a)
        all_groups.append(g)
        all_profiles.append(tab["profiles"])
    for k, data in [
        ("native", pd.DataFrame(nrows)),
        ("outer", pd.DataFrame(records)),
        ("groups", pd.concat(all_groups)),
        ("profiles", pd.concat(all_profiles)),
        ("assignments", pd.concat(assignments)),
        ("cores", pd.DataFrame(core_tables)),
    ]:
        data.to_csv(dst / (k + ".csv"), index=False)
    print(i, len(x), native["joint"][1]["moved"], flush=True)


if __name__ == "__main__":
    todo = list(map(int, sys.argv[1:])) or list(IDS)
    for i in todo:
        if i not in IDS:
            raise ValueError("Development cohort only")
        directory = OUT / str(i) / "ensemble"
        required = ["native"] + [
            f"{model}_{rep}" for model in ("hyper", "multi") for rep in range(4, 16)
        ]
        if not all((directory / (name + ".npz")).is_file() for name in required):
            raise FileNotFoundError(
                f"Incomplete ensemble for ID {i}. Run ensemble.py {i} first."
            )
        study_file(i)
