"""Common full-TV evaluation; replay the entire tree and feature selection on each draw."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from trees import branches, grow

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "dimensional_selection"))
from dimension_fit import old, load, real_dir, chance, local_scores, margins, IDS
from fast_tv import compact_geometry

OUT = HERE / "results"
METRICS = ("q", "c10", "sil", "unjustified", "worst", "bigq")


def quality(F, y):
    if len(np.unique(y)) < 2:
        raise ValueError("The array does not support two distinguishable groups")
    stats = compact_geometry(F, y)
    stats["sil"], stats["unjustified"] = local_scores(F, y)
    return stats


def fields(obj):
    return dict(
        k=obj.k,
        features=",".join(str(j + 1) for j in obj.features),
        active=",".join(str(j + 1) for j in obj.active),
        level=obj.level,
        coverage10=obj.coverage[0],
        radius=obj.radius,
    )


def details(x, F, y, names, keys, peers, arm, tree=None):
    """Report all positions in ballot order; a medoid is an observed precinct."""
    p = x / x.sum(1, keepdims=True)
    margin = margins(F, y)
    paths = {0: []}
    gain = []
    joint = []
    if tree:
        for i, (par, j, t, g) in enumerate(tree.splits):
            prefix = paths[par]
            gain.append(
                dict(
                    step=i + 1,
                    parent=par,
                    position=j + 1,
                    feature=names[j],
                    cut_pp=5 * t,
                    gain=g,
                )
            )
            for a in sorted(set(h for h, _, _ in prefix if h != j)):
                joint.append(dict(earlier=a + 1, later=j + 1, conditional_gain=g))
            paths[2 * i + 1] = prefix + [(j, t, False)]
            paths[2 * i + 2] = prefix + [(j, t, True)]
    centres = np.stack([p[y == h].mean(0) for h in range(y.max() + 1)])
    D = np.abs(centres[:, None] - centres).sum(2) * 0.5
    np.fill_diagonal(D, np.inf)
    groups = []
    profiles = []
    for h, centre in enumerate(centres):
        ix = np.flatnonzero(y == h)
        rival = D[h].argmin()
        gap = centre - centres[rival]
        top = np.abs(gap).argmax()
        within = F[np.ix_(ix, ix)]
        rep = ix[within.sum(1).argmin()]
        groups.append(
            dict(
                group=h + 1,
                n=len(ix),
                share=len(ix) / len(y),
                medoid_uik=keys.uik.iloc[rep],
                medoid_line=keys.source_line.iloc[rep],
                neighbour=rival + 1,
                centre_tv=D[h, rival],
                contrast=names[top],
                difference_pp=100 * gap[top],
                q95=np.quantile(within[np.triu_indices(len(ix), 1)], 0.95)
                if len(ix) > 1
                else np.nan,
                nonpositive=np.mean(margin[ix] <= 0),
                J_H=peers["hyper"][ix].mean(),
                J_M=peers["multi"][ix].mean(),
                rule=" и ".join(
                    f"{names[j]} {'≥' if right else '<'} {5 * t}%"
                    for j, t, right in paths[tree.leaves[h]]
                )
                if tree
                else "",
            )
        )
        for j, name in enumerate(names):
            profiles.append(
                dict(
                    group=h + 1,
                    position=j + 1,
                    feature=name,
                    mean=centre[j],
                    medoid=p[rep, j],
                )
            )
    assignments = (
        keys[["source_line", "uik"]]
        .copy()
        .assign(
            group=y + 1,
            margin=np.where(np.isfinite(margin), margin, np.nan),
            singleton=np.bincount(y)[y] == 1,
            J_H=peers["hyper"],
            J_M=peers["multi"],
        )
    )
    return {
        k: v.assign(arm=arm)
        for k, v in dict(
            groups=pd.DataFrame(groups),
            profiles=pd.DataFrame(profiles),
            assignments=assignments,
            splits=pd.DataFrame(
                gain,
                columns=["step", "parent", "position", "feature", "cut_pp", "gain"],
            ),
            interactions=pd.DataFrame(
                joint, columns=["earlier", "later", "conditional_gain"]
            ),
        ).items()
    }


def run(i):
    if i not in IDS:
        raise ValueError("This study only accepts the ten development IDs")
    dst = OUT / str(i)
    dst.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    f, x, names, *_ = load(i)
    arc = real_dir(i)
    prior = AREA / "dimensional_selection" / "results" / str(i)
    control = np.load(prior / "labels.npz")["FULL"]
    bench = pd.read_csv(prior / "native.csv").query("mask=='FULL'").iloc[0]
    F = old.exact_matrix(x, old.atom(x.shape[1]))
    base = branches(x)
    native = []
    data = []
    cache = {}
    native.append(dict(arm="control", k=bench.k, **{v: bench[v] for v in METRICS}))
    for arm, obj in base.items():
        np.testing.assert_array_equal(obj.predict(x), obj.y)
        sig = obj.y.tobytes()
        if sig not in cache:
            cache[sig] = quality(F, obj.y)
        native.append(dict(arm=arm, **fields(obj), **cache[sig]))
    peers = {
        a: {m: np.zeros(len(x)) for m in ["hyper", "multi"]}
        for a in ["control", "joint"]
    }
    # Paired comparisons at the joint tree's native k isolate the feature effect.
    matched = []
    for arm, obj in base.items():
        alt = (
            obj
            if obj.k == base["joint"].k
            else grow(
                x / x.sum(1)[:, None],
                20 * x // x.sum(1)[:, None],
                obj.features,
                fixed_k=base["joint"].k,
            )
        )
        sig = alt.y.tobytes()
        if sig not in cache:
            cache[sig] = quality(F, alt.y)
        matched.append(dict(arm=arm, **fields(alt), **cache[sig]))
    canon, order = old.canonical(x, names)
    for model in ["hyper", "multi"]:
        for j in range(4, 16):
            ref = (
                pd.read_csv(prior / f"{model}_{j:02}.csv").query("mask=='FULL'").iloc[0]
            )
            basep = np.load(arc / f"peers/{i:02}_{model}_{j:02}.npz")["joint"]
            assert np.isclose(basep.mean(), ref.J, atol=1e-6)
            peers["control"][model] += basep / 12
            data.append(
                dict(
                    arm="control",
                    model=model,
                    rep=j,
                    k=ref.k,
                    **{v: ref[v] for v in (*METRICS, "ari", "weak", "J")},
                )
            )
            a = old.draw(
                canon, 8121000 + i * 1000 + j + 100000 * (model == "multi"), model
            )[:, np.argsort(order)]
            fit = branches(a)
            full = old.exact_matrix(a, old.atom(a.shape[1]))
            scores = {}
            overlaps = {}
            for arm, obj in fit.items():
                sig = obj.y.tobytes()
                pair = (base[arm].y.tobytes(), sig)
                if sig not in scores:
                    scores[sig] = quality(full, obj.y)
                if pair not in overlaps:
                    overlaps[pair] = chance(base[arm].y, obj.y, 91000 + j)[:2]
                ari, peer = overlaps[pair]
                if arm == "joint":
                    peers[arm][model] += peer / 12
                data.append(
                    dict(
                        arm=arm,
                        model=model,
                        rep=j,
                        **fields(obj),
                        **scores[sig],
                        ari=ari,
                        weak=(peer < 0.5).mean(),
                        J=peer.mean(),
                    )
                )
    pieces = {}
    for arm, y, tree in [
        ("control", control, None),
        ("joint", base["joint"].y, base["joint"]),
    ]:
        for name, tab in details(x, F, y, names, f, peers[arm], arm, tree).items():
            pieces.setdefault(name, []).append(tab)
    for name, tables in pieces.items():
        pd.concat(tables, ignore_index=True).to_csv(dst / (name + ".csv"), index=False)
    for name, rows in [("native", native), ("replays", data), ("matched", matched)]:
        pd.DataFrame(rows).to_csv(dst / (name + ".csv"), index=False)
    print(i, len(x), base["joint"].k, round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(
            pool.map(
                run,
                [int(a) for a in sys.argv[1:]] or (7, 5, 3, 14, 17, 2, 6, 10, 16, 19),
            )
        )
