import argparse
import json
import time
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from engine import (
    FILES,
    FULL,
    ROOT,
    PROTOCOL,
    allowed,
    dist,
    feature_scores,
    fit,
    grid,
    maskid,
    noise,
    pairloss,
    project,
    quality,
    read_file,
    removed,
    save,
    split,
    stats_ari,
)


def run_file(path, out):
    out.mkdir(parents=True, exist_ok=True)
    _, allc, _, names = read_file(path)
    tr, te = split(len(allc))
    c = allc[tr]
    v = c.sum(1)
    p = c / v[:, None]
    F = dist(p)
    d = p.shape[1]
    alg, k, fallback = grid(c, out)
    scores = feature_scores(c, k, alg)
    scores.insert(1, "name", names)
    save(out / "scores.csv", scores)
    # Low independent type information and high model variance fraction as separate rankings.
    ranks = [
        scores.sort_values("type_R2").j.to_numpy() - 1,
        scores.sort_values("weight").j.to_numpy() - 1,
    ]
    specs = {FULL, "weighted"} | {maskid("drop", [j]) for j in range(d)}
    pairs = set(tuple(sorted([r.j - 1, r.partner - 1])) for r in scores.itertuples())
    if d == 4:
        pairs = set(combinations(range(d), 2))
    for pair in pairs:
        specs.add(maskid("pool", pair))
        specs.add(maskid("drop", pair))
    for order in ranks:
        for m in range(2, d):
            specs.update(maskid(mode, order[:m]) for mode in ["drop", "pool"])
    options = []
    ys = {}
    reps = {}
    timers = {}
    for spec in sorted(specs):
        start = time.perf_counter()
        D = dist(project(p, v, spec))
        y, med = fit(D, k, alg)
        q, *_ = quality(F, y, med)
        ys[spec] = y
        reps[spec] = []
        timers[spec] = time.perf_counter() - start
        dim = d - 1 if spec in [FULL, "weighted"] else d - len(removed(spec))
        options.append(dict(spec=spec, dim=dim, **q, **pairloss(D, F)))
    for j in range(8):
        pp, vv = noise(c, 4000 + j, "hyper")
        for spec in sorted(specs):
            start = time.perf_counter()
            y, _ = fit(dist(project(pp, vv, spec)), k, alg)
            reps[spec].append(adjusted_rand_score(ys[spec], y))
            timers[spec] += time.perf_counter() - start
    for q in options:
        q.update(**stats_ari(reps[q["spec"]]), seconds=timers[q["spec"]])
    z = pd.DataFrame(options)
    b = z[z.spec == FULL].iloc[0]
    z["admissible"] = allowed(z, b)
    targets = []
    z["pareto"] = True
    vec = z[["dim", "own", "q95", "loss99", "ari", "sil"]].to_numpy() * [
        1,
        1,
        1,
        1,
        -1,
        -1,
    ]
    for i in range(len(z)):
        z.loc[i, "pareto"] = not np.any(
            np.all(vec <= vec[i] + 1e-12, axis=1) & np.any(vec < vec[i] - 1e-12, axis=1)
        )
    for mode in ["drop", "pool"]:
        group = z[z.spec.str.startswith(mode)]
        good = group[
            group.admissible
            & group.pareto
            & (group.ari >= b.ari + PROTOCOL["min_ari_gain"])
        ]
        choice = (
            good.sort_values(["dim", "ari", "own"], ascending=[True, False, True]).iloc[
                0
            ]
            if len(good)
            else group.sort_values(
                ["admissible", "ari", "own"], ascending=[False, False, True]
            ).iloc[0]
        )
        targets.append(choice.spec)
    save(out / "options.csv", z)
    save(
        out / "discovery_ari.csv",
        [dict(spec=s, rep=j, ari=a) for s in reps for j, a in enumerate(reps[s])],
    )
    config = dict(
        algorithm=alg,
        k=k,
        compromise=fallback,
        targets=[FULL, *targets, "weighted"],
        n_train=len(tr),
        n_test=len(te),
    )
    (out / "locked.json").write_text(json.dumps(config, indent=2))
    print(path.name, config, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("tables", type=Path)
    a.add_argument("keys", nargs="+")
    args = a.parse_args()
    for key in args.keys:
        run_file(args.tables / FILES[key], ROOT / "results" / key)
