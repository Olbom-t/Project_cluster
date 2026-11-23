import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score
from engine import (
    FILES,
    FULL,
    ROOT,
    PROTOCOL,
    align,
    dist,
    fit,
    maskid,
    noise,
    pairloss,
    project,
    quality,
    read_file,
    reliability_weights,
    removed,
    repeat_counts,
    save,
    split,
    stats_ari,
)


def local(D, F, rad):
    # A tied reduced-space boundary uses source-row order.
    hits = 0
    for i, row in enumerate(D):
        v = row.round(12)
        v[i] = np.inf
        h = np.partition(v, 9)[9]
        ix = np.flatnonzero(v <= h)
        sel = ix[np.lexsort((ix, v[ix]))[:10]]
        hits += np.sum(F[i, sel] <= rad[i] + 0.001 + 1e-12)
    return hits / (len(F) * 10)


def interval(x, level):
    a = np.array(x)
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    s = rng.choice(a, (10000, len(a))).mean(1)
    return list(np.quantile(s, [level, 1 - level]))


def sol(D, k, alg, spec):
    if spec == "flat_plus":
        return fit(D, k + 1, alg)
    y, med = fit(D, k, alg)
    if spec != "split":
        return y, med
    own = D[np.arange(len(y)), med[y]]
    viable = np.bincount(y) >= 2
    target = np.argmax(np.where(viable, np.bincount(y, weights=own), -1))
    ix = np.flatnonzero(y == target)
    sy, sm = fit(D[np.ix_(ix, ix)], 2, "medoids")
    y[ix[sy == 1]] = k
    med = med.copy()
    med[target] = ix[sm[0]]
    return y, np.r_[med, ix[sm[1]]]


def phase(c, ids, cfg, out, tag):
    start = time.perf_counter()
    alg, k = cfg["algorithm"], cfg["k"]
    v = c.sum(1)
    p = c / v[:, None]
    n, d = p.shape
    F = dist(p)
    tmp = F.copy()
    np.fill_diagonal(tmp, np.inf)
    rad = np.partition(tmp, 9, axis=1)[:, 9].copy()
    del tmp
    targets = cfg["targets"]
    specs = list(targets) + ["split", "flat_plus"]
    specs = sorted(set(specs + [maskid("drop", [j]) for j in range(d)]))
    baseline = {}
    rows = []
    rr = []
    points = []
    groups = []
    cross = []
    cross_ref = {}
    for spec in specs:
        t = time.perf_counter()
        x = project(p, v, FULL if spec in ["split", "flat_plus"] else spec)
        D = dist(x)
        y, med = sol(D, k, alg, spec)
        q, grp, own, gap, sil = quality(F, y, med)
        met = pairloss(D, F)
        nn = local(D, F, rad)
        baseline[spec] = (y, med, grp, own, gap, sil)
        rows.append(
            dict(
                spec=spec,
                algorithm=alg,
                k=len(med),
                **q,
                **met,
                local=nn,
                seconds=time.perf_counter() - t,
                columns=x.shape[1],
                dim=(
                    d - 1
                    if spec in [FULL, "weighted", "split", "flat_plus"]
                    else d - len(removed(spec))
                )
            )
        )
    for model, reps in repeat_counts(tag):
        memberships = {s: np.zeros(n) for s in specs}
        jacs = {s: [] for s in specs}
        for rep in range(reps):
            seed = (
                (11000 if tag == "hold" else 21000)
                + (1000 if model == "multi" else 0)
                + rep
            )
            q, vv = noise(c, seed, model)
            baseD = dist(q)
            other = "hierarchy" if alg == "medoids" else "medoids"
            for spec in specs:
                t = time.perf_counter()
                D = (
                    baseD
                    if spec in [FULL, "split", "flat_plus"]
                    else dist(project(q, vv, spec))
                )
                yy, mm = sol(D, k, alg, spec)
                y = baseline[spec][0]
                ok, J = align(y, yy)
                memberships[spec] += ok
                jacs[spec].append(J)
                rr.append(
                    dict(
                        spec=spec,
                        model=model,
                        rep=rep,
                        ari=adjusted_rand_score(y, yy),
                        own_original=F[np.arange(n), mm[yy]].mean(),
                        elapsed=time.perf_counter() - t,
                    )
                )
                if tag == "hold" and spec in targets and rep < 6 and model == "hyper":
                    if rep == 0:
                        xx = project(p, v, spec)
                        zz, cc = fit(dist(xx), k, other)
                        qa, *_ = quality(F, zz, cc)
                        cross.append(
                            dict(spec=spec, algorithm=other, rep=-1, ari=np.nan, **qa)
                        )
                        cross_ref[spec] = zz
                    z, _ = fit(D, k, other)
                    cross.append(
                        dict(
                            spec=spec,
                            algorithm=other,
                            rep=rep,
                            ari=adjusted_rand_score(cross_ref[spec], z),
                        )
                    )
        for spec in specs:
            y, med, grp, own, gap, sil = baseline[spec]
            conf = memberships[spec] / reps
            if spec in targets + ["split", "flat_plus"]:
                for g in grp:
                    j = g["cluster"]
                    ix = np.flatnonzero(y == j)
                    md = med[j]
                    js = np.array(jacs[spec])[:, j]
                    groups.append(
                        dict(
                            model=model,
                            spec=spec,
                            **g,
                            J=js.mean(),
                            J10=np.quantile(js, 0.1),
                            J90=np.quantile(js, 0.9),
                            medoid_uik=ids[md],
                            shares=json.dumps(p[md].round(8).tolist()),
                            unstable=np.mean(
                                conf[ix] < PROTOCOL["assignment_confidence"]
                            )
                        )
                    )
                if tag == "all":
                    points.extend(
                        dict(
                            model=model,
                            spec=spec,
                            uik=id_,
                            cluster=cl,
                            own=o,
                            gap=b,
                            silhouette=ss,
                            assignment_probability=pr,
                        )
                        for id_, cl, o, b, ss, pr in zip(ids, y, own, gap, sil, conf)
                    )
            idx = next(i for i, r in enumerate(rows) if r["spec"] == spec)
            rows[idx]["uncertain_" + model] = np.mean(
                conf < PROTOCOL["assignment_confidence"]
            )
    repeats = pd.DataFrame(rr)
    for vrow in rows:
        spec = vrow["spec"]
        vrow["seconds"] += repeats[repeats.spec == spec].elapsed.sum()
        for model in ["hyper", "multi"]:
            a = repeats[
                (repeats.spec == spec) & (repeats.model == model)
            ].ari.to_numpy()
            b = repeats[
                (repeats.spec == FULL) & (repeats.model == model)
            ].ari.to_numpy()
            vrow.update({model + "_" + h: v for h, v in stats_ari(a).items()})
            vrow[model + "_delta"] = (a - b).mean()
            lo, hi = interval(a - b, PROTOCOL["familywise_one_sided"] / max(d, 3))
            vrow[model + "_lo"] = lo
            vrow[model + "_hi"] = hi
    for fn, data in [
        ("comparison", rows),
        ("groups", groups),
        ("repeats", rr),
        ("assignments", points),
        ("cross", cross),
    ]:
        if len(data):
            save(out / (tag + "_" + fn + ".csv"), data)
    print(tag, n, round(time.perf_counter() - start, 1), flush=True)


def run_file(path, out):
    cfg = json.loads((out / "locked.json").read_text())
    f, c, p, _ = read_file(path)
    tr, te = split(len(c))
    # Train prototype maps transport to disjoint precincts, with frozen weights on both sides.
    F = dist(p)
    trans = []
    for spec in cfg["targets"]:
        if spec == "weighted":
            x = p * reliability_weights(p[tr], c[tr].sum(1))
        else:
            x = project(p, c.sum(1), spec)
        y, med = fit(dist(x[tr]), cfg["k"], cfg["algorithm"])
        centers = tr[med]
        predicted = cdist(x[te], x[centers], "cityblock").argmin(1)
        ind, _ = fit(dist(x[te]), cfg["k"], cfg["algorithm"])
        trans.append(
            dict(
                spec=spec,
                transport_ari=adjusted_rand_score(predicted, ind),
                test_own=F[te, centers[predicted]].mean(),
            )
        )
    save(out / "transport.csv", trans)
    phase(c[te], f.uik.to_numpy()[te], cfg, out, "hold")
    phase(c, f.uik.to_numpy(), cfg, out, "all")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("tables", type=Path)
    a.add_argument("keys", nargs="+")
    args = a.parse_args()
    for key in args.keys:
        run_file(args.tables / FILES[key], ROOT / "results" / key)
