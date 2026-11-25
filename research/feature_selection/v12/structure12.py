from audit import HERE, old, np, pd
from metrics10 import CRIT
from scipy.stats import t
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage
import diptest
from collections import defaultdict

GRID = (2, 3, 4, 5, 6, 8, 12, 20, 32, 50, 80)
CRIT.update({k: t.ppf(1 - 0.05 / k, 7) for k in GRID})
LEVELS = (5, 10, 15, 20)


def key(r):
    return r["alg"], r["k"]


def setting(rows, target=0.90, mode="default"):
    # Only measured configurations participate. Ties are resolved deterministically.
    eligible = [r for r in rows if r["H"] >= 0.50 and r["M"] > 0 and r["sil"] > 0]
    pool = eligible or rows
    if mode == "pareto":

        def vec(r):
            return np.array([r["q"], -r["H"], r["k"]])

        frontier = [
            r
            for r in pool
            if not any(
                (vec(z) <= vec(r)).all() and (vec(z) < vec(r)).any() for z in pool
            )
        ]
        arr = np.stack([vec(r) for r in frontier])
        reg = (arr - arr.min(0)) / np.where(
            np.ptp(arr, axis=0) > 0, np.ptp(arr, axis=0), 1
        )
        return min(
            zip(frontier, reg.max(1)), key=lambda z: (z[1], z[0]["k"], key(z[0]))
        )[0], "pareto"

    def simple(rs):
        return min(rs, key=lambda r: (r["k"], -r["H"], -r["M"], -r["sil"], r["alg"]))

    if mode == "marginal":
        current = simple(pool)
        for k in sorted({r["k"] for r in pool}):
            feasible = [
                r
                for r in pool
                if r["k"] == k
                and k > current["k"]
                and (
                    r["c10"] > current["c10"] + 0.02
                    or r["q"] < current["q"] - old.v.eps(current["q"])
                )
                and r["H"] >= current["H"] - 0.10
                and r["sil"] >= current["sil"] - 0.10
            ]
            if feasible:
                current = simple(feasible)
        return current, "marginal"
    if mode == "default":
        # A separated stable scale can be informative even when sampling noise limits C10.
        coherent = [
            r
            for r in eligible
            if r["sil"] >= 0.5
            and min(r["H"], r["M"]) >= 0.8
            and r["c20"] >= target
            and r["bigq"] <= 0.20
        ]
        if coherent:
            best = max(r["sil"] for r in coherent)
            return simple([r for r in coherent if r["sil"] >= best - 0.02]), "separated"
    for lev in (10, 15, 20):
        good = [r for r in pool if r[f"c{lev}"] >= target - 1e-12]
        if good:
            return simple(good), ("" if eligible else "unsupported_") + f"C{lev}"
    # Minimise prevalence of large differences, subject to model support.
    best = max(r["c20"] for r in pool)
    near = [r for r in pool if r["c20"] >= best - 0.02 - 1e-12]
    q = min(r["q"] for r in near)
    return simple([r for r in near if r["q"] <= q + old.v.eps(q)]), (
        "" if eligible else "unsupported_"
    ) + "compromise"


def grids(c, s=None, *, seed=6120300):
    # Two-stage design. Search for resolution on at most 384 rows; all fits used for
    # output and all positive claims are recalculated on all rows.
    ix = old.panel(len(c), 384)
    a = c[ix]
    bits = old.atom(c.shape[1])
    s = s or bits
    return whole_grid(a, s, stability=True, seed=seed)


def whole_grid(c, s=None, *, stability=False, seed=6120300, keys=None):
    bits = old.atom(c.shape[1])
    s = s or bits
    F = old.exact_matrix(c, bits)
    D = F if s == bits else old.exact_matrix(c, s)
    order = old.order_matrix(F)
    rows = []
    labs = {}
    for alg in ("medoids", "hierarchy"):
        ks = [k for k in GRID if k < len(c) and (keys is None or (alg, k) in keys)]
        if not ks:
            continue
        for ident, (y, md) in old.v.fit_grid(D, ks, [alg]):
            k = ident[1]
            g = old.geometry(order, y, k, True)
            groups = g.pop("groups")
            near = F[np.arange(len(y)), md[y]]
            r = dict(
                alg=alg,
                k=k,
                **g,
                sil=old.silhouette(F, y, k),
                md50=np.median(near),
                md95=np.quantile(near, 0.95),
                single=(groups[:, 0] == 1).mean(),
                tiny=(groups[:, 0] < 5).mean(),
                group_data=groups,
            )
            for lev in LEVELS:
                r["obs" + str(lev)] = groups[
                    groups[:, 1] <= lev / 100 + 1e-12, 0
                ].sum() / len(y)
            rows.append(r)
            labs[ident] = y
    if stability:
        for h, m in enumerate(("hyper", "multi")):
            series = defaultdict(list)
            for j in range(3):
                x = old.draw(c, seed + 100000 * h + j, m)
                for ident, (z, _) in old.v.fit_grid(
                    old.exact_matrix(x, s), [k for k in GRID if k < len(c)]
                ):
                    if ident in labs:
                        series[ident].append(old.overlap(labs[ident], z)[0])
            for r in rows:
                r["HM"[h]] = np.mean(series[key(r)])
    return rows, labs


def flat(r):
    return {k: v for k, v in r.items() if k not in ("group_data", "jq")}


def oldrules(rows, cap):
    g = [r for r in rows if r["k"] in old.KS]
    choices = [r for r in g if r["k"] <= cap and r["k"] <= 12]
    from scipy.stats import rankdata

    while True:
        a = rankdata([r["q"] for r in choices], method="min")
        b = rankdata([-min(r["H"], r["M"]) for r in choices], method="min")
        best = min(
            zip(choices, a, b),
            key=lambda z: (max(z[1:]), min(z[1:]), z[0]["k"], z[0]["q"], z[0]["alg"]),
        )[0]
        if best["k"] == max(r["k"] for r in choices):
            break
        choices = [r for r in choices if r["k"] <= best["k"]]
    return {
        "9rank": best,
        "10rank": old.select_grid(g),
        "11rank": old.choose_resolution(g),
    }


def modes(rows, cap=12):
    d = {
        m: setting(rows, mode=m)[0]
        for m in ("default", "minimal", "marginal", "pareto")
    }
    for target in (0.8, 0.95):
        d[str(target)] = setting(rows, target)[0]
    return dict(d, **oldrules(rows, cap))


def chance(y, z, seed):
    # Permute the second partition, including its group sizes. Average over shuffled peers.
    ari, peer, grp = old.overlap(y, z)
    rng = np.random.default_rng(seed)
    nullp = 0.0
    nullg = 0.0
    for _ in range(32):
        _, p, g = old.overlap(y, rng.permutation(z))
        nullp += np.nan_to_num(p) / 32
        nullg += g / 32

    def adj(x, n):
        return (np.nan_to_num(x) - n) / np.maximum(1 - n, 1e-12)

    return ari, adj(peer, nullp), adj(grp, nullg)


def evaluate(c, s=None):
    panel_rows, panel_labels = grids(c, s)
    if len(c) <= 384:
        return panel_rows, panel_labels
    rows, labs = whole_grid(c, s)
    models = {key(r): (r["H"], r["M"]) for r in panel_rows}
    for r in rows:
        r["H"], r["M"] = models[key(r)]
    return rows, labs


def dip_p(c):
    p = c / c.sum(1, keepdims=True)
    p -= p.mean(0)
    _, _, axes = np.linalg.svd(p, full_matrices=False)
    ps = [
        diptest.diptest(np.ascontiguousarray(p @ a))[1]
        for a in axes[: min(3, len(axes) - 1)]
        if np.ptp(p @ a) > 1e-12
    ]
    return min(1, min(ps) * len(ps)) if ps else 1.0


def evaluate_outer(c, ident, s=None):
    # H and M are measured before inspecting the whole-file quality. Configurations
    # excluded by this mandatory gate cannot win when the gate has feasible members.
    pilots, _ = grids(c, s)
    scores = {key(r): (r["H"], r["M"]) for r in pilots}
    scopes = [
        set(scores),
        {k for k in scores if k[0] == ident[0]},
        {k for k in scores if k[1] == ident[1]},
    ]
    requested = {ident}
    for scope in scopes:
        supported = {k for k in scope if scores[k][0] >= 0.5 and scores[k][1] > 0}
        requested.update(supported or scope)

    def attach(keys):
        r, y = whole_grid(c, s, keys=keys)
        for z in r:
            z["H"], z["M"] = scores[key(z)]
        return r, y

    rows, labs = attach(requested)
    missing = set()
    for scope in scopes:
        if not any(
            key(r) in scope and r["sil"] > 0 and r["H"] >= 0.5 and r["M"] > 0
            for r in rows
        ):
            missing.update(scope - requested)
    if missing:
        rest, more = attach(missing)
        rows += rest
        labs.update(more)
    return rows, labs
