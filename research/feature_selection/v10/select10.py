import numpy as np
from scipy.stats import t, rankdata
from search10 import (
    SETTINGS,
    atom,
    coords,
    dist,
    expand,
    fit,
    fit_grid,
    historical,
    name,
    overlap,
    panel,
    project,
    search,
    stage_a,
    v,
)
from metrics10 import KS, ordered, geometry, deformation, projected_loss
from itertools import chain
from time import perf_counter


def compact(z):
    return {k: v for k, v in z.items() if k not in ("groups", "inner", "y", "s", "jq")}


def select_grid(rows, ks=KS):
    g = [r for r in rows if r["k"] in ks]
    a = np.array([[-r["c10"], r["q"], -min(r["H"], r["M"])] for r in g])
    # Ranks count competitors better by more than a practical margin.
    ranks = np.array(
        [1 + np.sum(a < z - np.array([0.02, 0.01, 0.02]) - 1e-12, axis=0) for z in a]
    )
    return min(
        zip(g, ranks),
        key=lambda it: (
            max(it[1]),
            sum(it[1]),
            it[0]["k"],
            -it[0]["c10"],
            it[0]["q"],
            it[0]["alg"],
        ),
    )[0]


def children(s, d):
    if sum(s) == (1 << d) - 1:
        return {q for q in expand(s) if coords(q, d) > 0}
    return {tuple(b for b in s if b != a) for a in s if len(s) > 1}


def rowkey(r):
    return (r["s"], r["alg"], r["k"])


class Trial:
    def __init__(self, c, settings=SETTINGS, seed=491031):
        self.c = np.asarray(c)
        if (
            c.ndim != 2
            or not (2 <= c.shape[1] <= 14 and 60 <= len(c) <= 5000)
            or not np.issubdtype(c.dtype, np.integer)
            or np.min(c) < 0
            or min(c.sum(1)) <= 0
        ):
            raise ValueError(
                "Expected 60–5000 valid rows of nonnegative integer counts and 2–14 columns"
            )
        self.d = c.shape[1]
        self.bits = atom(self.d)
        self.p = stage_a.shares(c)
        self.settings = settings
        self.seed = seed
        ix = panel(len(c), settings["panel"])
        self.a = c[ix]
        self.x = stage_a.shares(self.a)
        self.o = ordered(self.x)
        self.wo = None
        self.pert = [
            stage_a.shares(stage_a.draw(self.a, seed + 100000 * h, m))
            for h, m in enumerate(v.MODELS)
        ]
        self.grid = {}
        self.loss = {}
        self.whole = {}
        self.conf = {}
        self.exactloss = {self.bits: 0.0}
        self.local = []
        self.ks = [k for k in KS if k < len(self.x)]
        self.candidates, self.short, self.broad = search(
            c,
            panel_size=settings["panel"],
            pairs=settings["pairs"],
            beam=settings["beam"],
            finalists=settings["finalists"],
        )

    def stage(self, s):
        if s in self.grid:
            return self.grid[s]
        G = list(fit_grid(dist(project(self.x, s)), self.ks))
        rows = []
        for (alg, k), (y, _) in G:
            q = geometry(self.o, y, k)
            rows.append(
                dict(
                    **{a: b for a, b in q.items() if a not in ("groups", "jq")},
                    s=s,
                    alg=alg,
                    k=k,
                    y=y,
                )
            )
        for j, z in enumerate(self.pert):
            for r, (_, (y, _)) in zip(rows, fit_grid(dist(project(z, s)), self.ks)):
                r["HM"[j]] = overlap(r["y"], y)[0]
        self.loss[s] = deformation(self.x, s)
        for r in rows:
            r["loss"] = self.loss[s]
        self.grid[s] = rows
        return rows

    def full(self, r):
        key = rowkey(r)
        if key not in self.whole:
            if self.wo is None:
                self.wo = ordered(self.p)
            z, _ = fit(dist(project(self.p, r["s"])), key[1:])
            self.whole[key] = dict(
                **geometry(self.wo, z, r["k"], True),
                s=r["s"],
                alg=r["alg"],
                k=r["k"],
                y=z,
            )
        return self.whole[key]

    def stability(self, r):
        key = rowkey(r)
        if key not in self.conf:
            # Independent validation panel (disjoint up to sample availability).
            if not hasattr(self, "valid"):
                perm = np.random.default_rng(104971).permutation(len(self.c))
                n = min(256, len(self.c))
                a = perm[-n:]
                cc = self.c[np.sort(a)]
                self.valid = stage_a.shares(cc)
                self.draws = [
                    [
                        stage_a.shares(
                            stage_a.draw(cc, self.seed + 700000 + 50000 * h + i, m)
                        )
                        for i in range(12)
                    ]
                    for h, m in enumerate(v.MODELS)
                ]
            s = r["s"]
            y, _ = fit(dist(project(self.valid, s)), key[1:])
            scores = np.empty((2, 12, 2))
            for h in range(2):
                for i, x in enumerate(self.draws[h]):
                    z, _ = fit(dist(project(x, s)), key[1:])
                    ar, pe, _ = overlap(y, z)
                    scores[h, i] = ar, np.nan_to_num(pe).mean()
            self.conf[key] = scores
        return self.conf[key]

    def proxyviol(self, r, base):
        return (
            int(r["c10"] + 0.02 < base["c10"])
            + int(r["q"] > base["q"] + v.eps(base["q"]))
            + sum(int(r[m] + 0.02 < base[m]) for m in "HM")
        )

    def finalists(self, rows, base):
        # Nominate contestants at every dimension. The two directions share all.
        nominated = {}
        curve = []
        for dim in sorted({coords(r["s"], self.d) for r in rows}):
            g = [r for r in rows if coords(r["s"], self.d) == dim]
            axes = [
                lambda r: (
                    self.proxyviol(r, base),
                    -min(r["H"], r["M"]),
                    r["q"],
                    r["loss"],
                ),
                lambda r: (
                    r["loss"] > 0.02,
                    self.proxyviol(r, base),
                    r["loss"],
                    r["q"],
                ),
                lambda r: (self.proxyviol(r, base), -r["c10"], r["q"], r["loss"]),
            ]
            for j, fn in enumerate(axes):
                win = min(g, key=lambda r: (fn(r), r["s"]))
                curve.append(dict(**compact(win), spec=name(win["s"]), dim=dim, axis=j))
                nominated[rowkey(win)] = win
        # Across dimension preserve low dimension, quality, stability and geometry leaders.
        opts = [r for r in nominated.values() if coords(r["s"], self.d) < self.d - 1]
        locked = {}
        for rule in [
            lambda r: (self.proxyviol(r, base), coords(r["s"], self.d), r["loss"]),
            lambda r: (self.proxyviol(r, base), -min(r["H"], r["M"]), r["loss"]),
            lambda r: (self.proxyviol(r, base), -r["c10"], r["q"]),
            lambda r: (
                r["loss"] > 0.02,
                self.proxyviol(r, base),
                coords(r["s"], self.d),
                r["loss"],
            ),
            lambda r: (r["loss"], self.proxyviol(r, base), coords(r["s"], self.d)),
        ]:
            if opts:
                r = min(opts, key=lambda r: (rule(r), r["s"]))
                locked[rowkey(r)] = r
        return locked, curve

    def certify(self, r, base, tests):
        a, b = self.full(r), self.full(base)
        tol = v.eps(b["q"])
        upper = (
            a["q"]
            - b["q"]
            + t.ppf(1 - 0.05 / max(1, tests), 7)
            * np.sqrt(7)
            * np.std(a["jq"] - b["jq"])
        )
        a["upper_delta_q"] = upper
        ge = (
            upper <= tol + 1e-12
            and a["c10"] >= b["c10"] - 0.02 - 1e-12
            and a["bigq"] <= b["bigq"] + v.eps(b["bigq"]) + 1e-12
            and a["worst"] <= b["worst"] + v.eps(b["worst"]) + 1e-12
        )
        if "loss" not in a:
            s = r["s"]
            if s not in self.exactloss:
                self.exactloss[s] = projected_loss(*self.wo[:3], project(self.p, s))
            a["loss"] = self.exactloss[s]
        a["relative_geometry"] = bool(ge)
        if not ge:
            return False, False, False
        diff = self.stability(r) - self.stability(base)
        lo = diff.mean(1) - t.ppf(1 - 0.05 / max(1, tests), 11) * diff.std(
            1, ddof=1
        ) / np.sqrt(12)
        for i, m in enumerate("HM"):
            a["lo_ari_" + m] = lo[i, 0]
            a["lo_peer_" + m] = lo[i, 1]
        ni = np.min(lo) >= -0.02 - 1e-12
        gain = bool(np.any((lo[:, 0] > 0) & (diff.mean(1)[:, 0] >= 0.02)))
        return bool(ni), bool(ni and a["loss"] <= 0.02 + 1e-12), gain

    def run(self, also_short=False):
        for s in sorted(self.candidates):
            self.stage(s)
        base = select_grid(self.grid[self.bits])
        modes = {}
        for mode in ("fixed", "adaptive"):

            def choose(s):
                g = self.stage(s)
                return (
                    select_grid(g)
                    if mode == "adaptive"
                    else next(
                        r for r in g if (r["alg"], r["k"]) == (base["alg"], base["k"])
                    )
                )

            rows = [choose(s) for s in sorted(self.candidates)]
            lock, curve = self.finalists(rows, base)
            # Historical proposals go through precisely the same tests on each file.
            for s in historical(self.d):
                r = choose(s)
                lock[rowkey(r)] = r
            modes[mode] = [choose, lock, curve]

        # Closures below bind the mode explicitly through this indexed accessor.
        def pick(s, mode):
            g = self.stage(s)
            return (
                select_grid(g)
                if mode == "adaptive"
                else next(
                    r for r in g if (r["alg"], r["k"]) == (base["alg"], base["k"])
                )
            )

        combined = {k[0] for _, lock, _ in modes.values() for k in lock}
        conclusions = {}
        lines = []
        for mode, (_, lock, curve) in modes.items():
            pending = {s for s in combined if coords(s, self.d) < self.d - 1}
            known = {}
            # Predeclared alpha budget for two search phases and up to d-1 local looks.
            tests = max(1, 2 * self.d * (len(pending) + self.d * (self.d - 1) // 2))
            visited = set()
            while pending:
                for s in sorted(pending):
                    r = pick(s, mode)
                    flags = self.certify(r, base, tests)
                    known[s] = (r, flags)
                    lines.append(
                        dict(
                            mode=mode,
                            spec=name(s),
                            alg=r["alg"],
                            k=r["k"],
                            dim=coords(s, self.d),
                            cluster=flags[0],
                            geometry=flags[1],
                            gain=flags[2],
                            local=s not in combined,
                            **{
                                k: v
                                for k, v in compact(self.full(r)).items()
                                if k not in ("alg", "k")
                            },
                        )
                    )
                visited.update(pending)
                pending = set()
                for idx, direction in enumerate(("cluster", "geometry")):
                    ok = [r for r, flags in known.values() if flags[idx]]
                    winner = (
                        min(
                            ok,
                            key=lambda r: (
                                coords(r["s"], self.d),
                                self.full(r)["loss"],
                                r["k"],
                                -self.full(r)["c10"],
                                r["s"],
                            ),
                        )
                        if ok
                        else base
                    )
                    conclusions[(mode, direction)] = winner
                    if winner is not base:
                        ext = children(winner["s"], self.d)
                        self.local.append(
                            (mode, direction, name(winner["s"]), len(ext))
                        )
                        pending.update(ext - visited)
            for direction in ("cluster", "geometry"):
                conclusions.setdefault((mode, direction), base)
        return base, conclusions, {m: v[2] for m, v in modes.items()}, lines
