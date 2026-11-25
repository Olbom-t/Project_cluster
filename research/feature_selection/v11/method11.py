"""Two independent decisions over the frozen v10 numeric candidate family."""

from distances import *
from numba import njit
from scipy.stats import t
from functools import lru_cache
from select10 import children


@lru_cache(None)
def quantile(df, alpha):
    return t.ppf(1 - alpha, df)


@njit(cache=True)
def silhouette(F, y, k):
    n = len(y)
    sizes = np.bincount(y, minlength=k)
    total = 0.0
    for i in range(n):
        if sizes[y[i]] == 1:
            continue
        sums = np.zeros(k)
        for j in range(n):
            sums[y[j]] += F[i, j]
        own = sums[y[i]] / (sizes[y[i]] - 1)
        other = 1e9
        for g in range(k):
            if g != y[i]:
                other = min(other, sums[g] / sizes[g])
        if max(own, other) > 0:
            total += (other - own) / max(own, other)
    return total / n


def reconstruct(c, s):
    p = stage_a.shares(c)
    masks = list(s)
    missing = ((1 << c.shape[1]) - 1) ^ sum(s)
    if missing:
        masks.append(missing)
    err = np.zeros(len(c))
    folds = np.random.default_rng(62018).permutation(len(c)) % 4
    for f in range(4):
        val = folds == f
        for mask in masks:
            idx = [j for j in range(p.shape[1]) if mask >> j & 1]
            if len(idx) == 1:
                continue
            mean = p[~val][:, idx].mean(0)
            w = mean / mean.sum() if mean.sum() else np.full(len(idx), 1 / len(idx))
            block = p[val][:, idx]
            err[val] += 0.5 * np.abs(block - block.sum(1)[:, None] * w).sum(1)
    return float(err.max())


def choose_resolution(grid):
    def prefer(g):
        best = max(r["sil"] for r in g)
        a = [r for r in g if r["sil"] >= best - 0.02 - 1e-12]
        return min(a, key=lambda r: (-min(r["H"], r["M"]), r["q"], r["alg"]))

    current = prefer([r for r in grid if r["k"] == 3])
    for k in sorted({r["k"] for r in grid if r["k"] > 3}):
        eligible = []
        for r in grid:
            if r["k"] != k:
                continue
            if min(r[m] - current[m] for m in ("H", "M", "sil")) < -0.02 - 1e-12:
                continue
            gain = max(0.0, current["q"] - 0.10) - max(0.0, r["q"] - 0.10)
            jack = np.maximum(current["jq"] - 0.10, 0) - np.maximum(r["jq"] - 0.10, 0)
            quality = (
                gain > v.eps(current["q"])
                and gain > quantile(7, 0.05) * np.sqrt(7) * jack.std()
            )
            separation = r["sil"] > current["sil"] + 0.02 and r["q"] <= current[
                "q"
            ] + v.eps(current["q"])
            if quality or separation:
                eligible.append(r)
        if eligible:
            current = prefer(eligible)
    return current


def status(diff, multiplicity, reps, looks=3):
    # IUT across H/M and ARI/peer. Separate error allocation for the union of harm claims.
    avg = diff.mean(1)
    se = diff.std(1, ddof=1) / np.sqrt(reps)
    a = 0.025 / (multiplicity * looks)
    lo = avg - quantile(reps - 1, a) * se
    hi = avg + quantile(reps - 1, a / 4) * se
    verdict = (
        "NI"
        if lo.min() > -0.02 + 1e-12
        else "harm"
        if hi.min() < -0.02 - 1e-12
        else "uncertain"
    )
    # Positive ARI gain in either model is a union of two opportunities.
    gain = bool(
        np.any(
            (avg[:, 0] >= 0.02) & (avg[:, 0] - quantile(reps - 1, a / 2) * se[:, 0] > 0)
        )
    )
    return verdict, lo, hi, gain


def draw(c, seed, model, fraction=0.95):
    if fraction == 0.95:
        return stage_a.draw(c, seed, model)
    rng = np.random.default_rng(seed)
    n = c.sum(1)
    h = np.maximum(1, np.rint(fraction * n).astype(int))
    if model == "hyper":
        return np.stack(
            [rng.multivariate_hypergeometric(x, int(t)) for x, t in zip(c, h)]
        )
    if model == "multi":
        return np.stack([rng.multinomial(int(t), x / N) for x, t, N in zip(c, h, n)])
    raise ValueError(model)


class Pipeline:
    def __init__(self, c, ids=None, fraction=0.95):
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0,1]")
        self.fraction = fraction
        self.c, self.order = canonical(c, ids)
        self.n, self.d = self.c.shape
        self.bits = atom(self.d)
        ix = panel(self.n, 256)
        self.a = self.c[ix]
        self.F = exact_matrix(self.a, self.bits)
        self.o = order_matrix(self.F)
        checked, short, _ = search(self.c)
        self.pool = (checked if self.d <= 6 else short) | {self.bits}
        self.pool = {
            s for s in self.pool if coords(s, self.d) < self.d - 1 or s == self.bits
        }
        self.noises = [
            [draw(self.a, 2900100 + 200000 * h + i, m, self.fraction) for i in range(4)]
            for h, m in enumerate(v.MODELS)
        ]
        self.grids = {}
        self.gs = {}
        self.whole = {}
        self.log = []
        self.conf = {}
        self.wo = None
        self.largeF = None

    def external(self, s):
        return remap(s, self.order)

    def grid(self, s):
        if s in self.grids:
            return self.grids[s]
        ks = [k for k in KS if k < len(self.a)]
        D = self.F if s == self.bits else exact_matrix(self.a, s)
        grid = []
        for (alg, k), (y, md) in v.fit_grid(D, ks):
            g = geometry(self.o, y, k, True)
            grid.append(
                dict(s=s, alg=alg, k=k, y=y, md=md, sil=silhouette(self.F, y, k), **g)
            )
        for h, m in enumerate("HM"):
            series = []
            bigj = []
            smallj = []
            for a in self.noises[h]:
                out = []
                lg = []
                sm = []
                for r, (_, (z, _)) in zip(grid, v.fit_grid(exact_matrix(a, s), ks)):
                    ar, _, gj = overlap(r["y"], z)
                    out.append(ar)
                    sizes = np.bincount(r["y"])
                    lg.append(gj[sizes.argmax()])
                    sm.append(np.mean(gj[sizes <= np.median(sizes)]))
                series.append(out)
                bigj.append(lg)
                smallj.append(sm)
            for r, ar, lj, sj in zip(
                grid, np.mean(series, 0), np.mean(bigj, 0), np.mean(smallj, 0)
            ):
                r[m] = ar
                r["largeJ_" + m] = lj
                r["smallJ_" + m] = sj
        self.grids[s] = grid
        return grid

    def obs(self, s):
        if s not in self.gs:
            # A single violated pair on a subset is a valid lower bound for the full maximum.
            a = losses(self.a, s)
            rec = reconstruct(self.c, s)
            scope = "panel_witness"
            if a["maxloss"] <= 0.02 + 1e-14 or self.n == len(self.a):
                a = losses(self.c, s) if self.n != len(self.a) else a
                scope = "all_pairs"
            self.gs[s] = dict(
                **a,
                reconstruction=rec,
                scope=scope,
                metric_ok=scope == "all_pairs" and a["maxloss"] <= 0.02 + 1e-14,
            )
        return self.gs[s]

    def full(self, key):
        if key not in self.whole:
            if self.wo is None:
                self.largeF = exact_matrix(self.c, self.bits)
                self.wo = order_matrix(self.largeF)
            s, alg, k = key
            D = self.largeF if s == self.bits else exact_matrix(self.c, s)
            y, md = fit(D, (alg, k))
            if s != self.bits and self.obs(s)["scope"] != "all_pairs":
                u, w = self.wo[1:3]
                delta = self.wo[0] - D[u, w]
                self.gs[s].update(
                    loss99=float(np.quantile(delta, 0.99)),
                    maxloss=float(np.max(delta)),
                    scope="all_pairs",
                    nummax=None,
                )
            self.whole[key] = dict(
                **geometry(self.wo, y, k, True), y=y, sil=silhouette(self.largeF, y, k)
            )
        return self.whole[key]

    def run(self, *, assignments_only=False):
        arms = {}
        reduced = sorted(self.pool - {self.bits})
        base = choose_resolution(self.grid(self.bits))
        ref = rowkey(base)
        for s in sorted(self.pool):
            gg = self.grid(s)
            fixed = next(r for r in gg if (r["alg"], r["k"]) == ref[1:])
            arms[s] = (fixed, choose_resolution(gg))
            self.obs(s)

        def geo_rank(s):
            g = self.obs(s)
            return (
                not g["exact"],
                coords(s, self.d),
                g["maxloss"],
                g["reconstruction"],
                s,
            )

        choices = [
            s
            for s in reduced
            if self.obs(s)["metric_ok"]
            and self.obs(s)["reconstruction"] <= 0.02 + 1e-14
        ]
        geom = min(choices, key=geo_rank) if choices else self.bits
        # Keep the original family and budget. Local search exhausts immediate children of the geometric winner.
        while geom != self.bits:
            options = children(geom, self.d)
            good = []
            for s in options:
                g = self.obs(s)
                if g["metric_ok"] and g["reconstruction"] <= 0.02 + 1e-14:
                    good.append(s)
            winner = min([geom] + good, key=geo_rank)
            if winner == geom:
                break
            geom = winner
        if geom not in arms:
            gg = self.grid(geom)
            arms[geom] = (
                next(r for r in gg if (r["alg"], r["k"]) == ref[1:]),
                choose_resolution(gg),
            )
        locked = {geom} if geom != self.bits else set()
        for arm in range(2):

            def viol(s):
                r = arms[s][arm]
                return (
                    int(r["q"] > base["q"] + v.eps(base["q"]))
                    + int(r["c10"] < base["c10"] - 0.02)
                    + int(r["sil"] < base["sil"] - 0.02)
                    + sum(r[m] < base[m] - 0.02 for m in ("H", "M"))
                )

            if reduced:
                locked.add(
                    min(
                        reduced,
                        key=lambda s: (
                            viol(s),
                            coords(s, self.d),
                            self.obs(s)["loss99"],
                            s,
                        ),
                    )
                )
                locked.add(
                    min(
                        reduced,
                        key=lambda s: (
                            viol(s),
                            -min(arms[s][arm]["H"], arms[s][arm]["M"]),
                            self.obs(s)["loss99"],
                            s,
                        ),
                    )
                )
        keys = {rowkey(r) for s in locked for r in arms[s]}
        self.locked = locked
        self.confirm(keys, ref, assignments_only)
        bchoices = {}
        for j, mode in enumerate(("fixed", "adaptive")):
            ok = [
                s
                for s in locked
                if self.conf[rowkey(arms[s][j])]["cluster"]
                and self.conf[rowkey(arms[s][j])]["status"] == "NI"
                and self.conf[rowkey(arms[s][j])]["deployment"]
            ]
            bchoices[mode] = (
                rowkey(
                    arms[
                        min(
                            ok,
                            key=lambda s: (coords(s, self.d), self.obs(s)["loss99"], s),
                        )
                    ][j]
                )
                if ok
                else ref
            )
        self.arms = arms
        return dict(
            base=ref,
            A=rowkey(arms[geom][1]),
            B=bchoices["adaptive"],
            fixed_B=bchoices["fixed"],
        )

    def confirm(self, keys, ref, assignments_only=False):
        base = self.full(ref)
        M = max(1, len(keys))
        live = set(keys)
        for key in keys:
            r = self.full(key)
            dq = r["q"] - base["q"]
            e = v.eps(base["q"])
            se = np.sqrt(7) * (r["jq"] - base["jq"]).std()
            upper = dq + quantile(7, 0.05 / M) * se
            conditions = dict(
                q=upper <= e + 1e-12,
                c10=r["c10"] >= base["c10"] - 0.02 - 1e-12,
                sil=r["sil"] >= base["sil"] - 0.02 - 1e-12,
                big=r["bigq"] <= base["bigq"] + v.eps(base["bigq"]) + 1e-12,
                worst=r["worst"] <= base["worst"] + v.eps(base["worst"]) + 1e-12,
            )
            self.conf[key] = dict(
                cluster=all(conditions.values()),
                failed=",".join(k for k, b in conditions.items() if not b),
                q_upper=upper,
                family=M,
            )
        if assignments_only:
            # Relative cluster sufficiency on the entire file is mandatory for B.
            # This optional path only returns decisions, retaining the original
            # family size and draw indices for every potentially admissible pair.
            live = {key for key in keys if self.conf[key]["cluster"]}
            for key in keys - live:
                self.conf[key].update(
                    status="not_needed_for_selection", gain=False, reps=0
                )
        prev = 0
        scores = {key: [[], []] for key in keys | {ref}}
        for R in (12, 32, 96):
            if not live and (prev or assignments_only):
                break
            active = live | {ref}
            for h, m in enumerate(v.MODELS):
                for i in range(prev, R):
                    c = draw(self.c, 50680100 + 100000 * h + i, m, self.fraction)
                    for s in sorted({k[0] for k in active}):
                        D = exact_matrix(c, s)
                        for alg in ("medoids", "hierarchy"):
                            ks = sorted(k[2] for k in active if k[:2] == (s, alg))
                            if ks:
                                for (_, k), (y, _) in v.fit_grid(D, ks, [alg]):
                                    key = (s, alg, k)
                                    ar, pe, _ = overlap(self.full(key)["y"], y)
                                    scores[key][h].append(
                                        [ar, np.nan_to_num(pe).mean()]
                                    )
            for key in list(live):
                vals = np.array(scores[key])
                delta = vals - np.array(scores[ref])
                status0, lo, hi, gain = status(delta, M, R)
                self.conf[key].update(status=status0, gain=gain, reps=R)
                for h, m in enumerate("HM"):
                    self.conf[key][m] = vals[h, :, 0].mean()
                    self.conf[key]["base_" + m] = np.mean(scores[ref][h], axis=0)[0]
                    for j, met in enumerate(("ari", "peer")):
                        self.conf[key]["lo_" + met + m] = lo[h, j]
                        self.conf[key]["hi_" + met + m] = hi[h, j]
                if status0 != "uncertain":
                    live.remove(key)
            prev = R
        for key in keys:
            z = self.conf[key]
            a = self.obs(key[0])
            sufficient = a["metric_ok"] and a["reconstruction"] <= 0.02 + 1e-14
            z["deployment"] = (
                sufficient or z["gain"] or z["q_upper"] < -v.eps(base["q"])
            )
        self.conf[ref] = dict(
            cluster=True,
            status="reference",
            gain=False,
            reps=prev,
            family=M,
            H=np.mean(scores[ref][0], 0)[0] if prev else np.nan,
            M=np.mean(scores[ref][1], 0)[0] if prev else np.nan,
        )
