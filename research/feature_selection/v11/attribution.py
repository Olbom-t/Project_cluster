"""Paired component substitutions on the historical 84 simulations; ordinary choices see no truth."""

from common import *
from scipy.stats import rankdata, t
from functools import lru_cache
from selection9 import geometry as geom9
from metrics10 import deformation
from itertools import product


@lru_cache(None)
def critical(a, df):
    return t.ppf(1 - a, df)


def rank(g, style, cover):
    if style == "tol" and cover:
        return select_grid(g)
    A = np.array(
        [[r["q"], -min(r["H"], r["M"])] + ([-r["c10"]] if cover else []) for r in g]
    )
    if style == "tol":
        rr = np.array(
            [
                1
                + (
                    A < x - np.array([0.01, 0.02] + ([0.02] if cover else [])) - 1e-12
                ).sum(0)
                for x in A
            ]
        )
    else:
        rr = rankdata(A, axis=0, method="min")
    return min(
        zip(g, rr),
        key=lambda z: (max(z[1]), sum(z[1]), z[0]["k"], z[0]["q"], z[0]["alg"]),
    )[0]


class Audit:
    def __init__(self, c, key):
        self.c = c
        self.p = stage_a.shares(c)
        self.F = dist(self.p)
        self.o = ordered(self.p)
        self.bits = atom(c.shape[1])
        self.sc, self.i = map(int, key.split("_"))
        bank = pd.read_csv(OUT / "banks" / (key + ".csv"), dtype={"s": str})
        self.b9 = bank[(bank.ver == 9) & (bank["mode"] == "base")].iloc[0]
        self.banks = {
            9: set(
                bank.loc[
                    (bank.ver == 9)
                    & (bank["mode"] == "adaptive")
                    & (bank.direction == "geometry"),
                    "s",
                ].map(spec)
            ),
            10: set(
                bank.loc[(bank.ver == 10) & (bank["mode"] != "base"), "s"].map(spec)
            ),
        }
        self.bank9keys = {
            spec(r.s): (r.alg, r.k)
            for r in bank[
                (bank.ver == 9)
                & (bank["mode"] == "adaptive")
                & (bank.direction == "geometry")
            ].itertuples()
        }
        self.bank9keys[self.bits] = (self.b9.alg, self.b9.k)
        self.T9 = max(
            1,
            len(
                bank[(bank.ver == 9) & (bank["mode"] != "base")].drop_duplicates(
                    ["s", "alg", "k"]
                )
            ),
        )
        self.T10 = (
            2 * c.shape[1] * (len(self.banks[10]) + c.shape[1] * (c.shape[1] - 1) // 2)
        )
        self.train = [
            [
                stage_a.shares(stage_a.draw(c, 224001 + h * 10000 + i, m))
                for i in range(2)
            ]
            for h, m in enumerate(v.MODELS)
        ]
        self.valid = [
            [
                stage_a.shares(stage_a.draw(c, 8237401 + h * 10000 + i, m))
                for i in range(24)
            ]
            for h, m in enumerate(v.MODELS)
        ]
        self.rows = {}
        self.noise = {}
        self.g9 = {}
        self.loss = {}

    def stage(self, s):
        if s in self.rows:
            return self.rows[s]
        D = dist(project(self.p, s))
        self.loss[s] = deformation(self.p, s)
        g = []
        for (alg, k), (y, md) in v.fit_grid(D, KS):
            geom = geometry(self.o, y, k, True)
            g.append(dict(s=s, alg=alg, k=k, y=y, md=md, **geom))
        for h, m in enumerate("HM"):
            vals = [
                [
                    overlap(r["y"], z)[0]
                    for r, (_, (z, _)) in zip(g, v.fit_grid(dist(project(x, s)), KS))
                ]
                for x in self.train[h]
            ]
            for r, val in zip(g, np.mean(vals, 0)):
                r[m] = val
        self.rows[s] = g
        return g

    def scores(self, r, n=24):
        key = rowkey(r)
        if key not in self.noise:
            self.noise[key] = [[], []]
        out = self.noise[key]
        for h in range(2):
            for i in range(len(out[h]), n):
                z, _ = fit(dist(project(self.valid[h][i], key[0])), key[1:])
                a, p, _ = overlap(r["y"], z)
                aligned, _ = v.old.align(r["y"], z)
                out[h].append([a, np.nan_to_num(p).mean(), aligned.mean()])
        return np.array([v0[:n] for v0 in out])

    def oldgeom(self, r, threshold):
        code = (rowkey(r), threshold)
        if code not in self.g9:
            self.g9[code] = geom9(
                self.F,
                r["y"],
                r["md"],
                threshold,
                np.random.default_rng(62004).permutation(len(self.c)) % 8,
            )
        return self.g9[code]

    def output(self, opts):
        grid, style, cover, bank, gate, panelon, corr, reps = opts

        def choose(s):
            gg = self.stage(s)
            if grid == "native" and s in self.bank9keys:
                return next(r for r in gg if (r["alg"], r["k"]) == self.bank9keys[s])
            cap = (
                self.b9.k
                if grid in ("cap", "native")
                else 12
                if grid == "short"
                else 80
            )
            return rank([r for r in gg if r["k"] <= cap], style, cover)

        ref = choose(self.bits)
        valid = []
        audit = []
        count = self.T9 if corr == "old" else self.T10
        alpha = 0.05 / count
        for s in sorted(self.banks[bank]):
            if coords(s, len(self.bits)) >= len(self.bits) - 1:
                continue
            r = choose(s)
            if self.loss[s] > 0.02 + 1e-12:
                continue
            if gate == "old":
                threshold = ref["q"] + v.eps(ref["q"])
                x, j = self.oldgeom(r, threshold)
                b, jb = self.oldgeom(ref, threshold)
                margin = [
                    v.eps(b[0]),
                    min(0.005, 0.05 * max(b[1], 0.02)),
                    0.02,
                    v.eps(b[3]),
                    v.eps(b[4]),
                    0.02,
                ]
                ok = np.all(
                    x - b + critical(alpha, 7) * np.sqrt(7) * (j - jb).std(0)
                    <= np.array(margin) + 1e-12
                )
            else:
                ok = (
                    r["q"]
                    - ref["q"]
                    + critical(alpha, 7) * np.sqrt(7) * (r["jq"] - ref["jq"]).std()
                    <= v.eps(ref["q"]) + 1e-12
                    and r["c10"] >= ref["c10"] - 0.02 - 1e-12
                    and all(
                        r[z] <= ref[z] + v.eps(ref[z]) + 1e-12
                        for z in ["bigq", "worst"]
                    )
                )
            if not ok:
                continue
            # n=180 <256; v10 panel is the full ordered matrix in every one of these 84 trials.
            if panelon:
                assert len(self.c) <= 256
            delta = (self.scores(r, reps) - self.scores(ref, reps))[
                :, :, : 3 if gate == "old" else 2
            ]
            lo = delta.mean(1) - critical(alpha, reps - 1) * delta.std(
                1, ddof=1
            ) / np.sqrt(reps)
            if lo.min() >= -0.02 - 1e-12:
                valid.append(r)
        selected = (
            min(
                valid,
                key=lambda r: (
                    coords(r["s"], len(self.bits)),
                    r["k"],
                    -min(r["H"], r["M"]),
                    r["q"],
                    r["s"],
                ),
            )
            if valid
            else ref
        )
        return selected


def jobs():
    old = ["native", "classic", False, 9, "old", False, "old", 24]
    seq = [("00_native_settings", old.copy())]
    for name0, i, val in [
        ("01_rank_common_panel", 0, "cap"),
        ("02_remove_cap", 0, "short"),
        ("03_extend_grid", 0, "wide"),
        ("04_tolerant_ranks", 1, "tol"),
        ("05_add_C10", 2, True),
        ("06_replace_screen", None, None),
        ("07_replace_finalists", 3, 10),
        ("08_replace_gates", 4, "new"),
        ("09_validation_panel", 5, True),
        ("10_multiplicity", 6, "new"),
        ("11_repeats", 7, 12),
    ]:
        if i is not None:
            old[i] = val
        seq.append((name0, old.copy()))
    for grid, style, cover in product(
        ["cap", "short", "wide"], ["classic", "tol"], [False, True]
    ):
        seq.append(
            (
                f"factor_{grid}_{style}_{int(cover)}",
                [grid, style, cover, 9, "old", False, "old", 24],
            )
        )
    # Reverse substitutions at the new endpoint; characterize interactions.
    for tag, i, val in [
        ("short", 0, "short"),
        ("cap", 0, "cap"),
        ("no_C10", 2, False),
        ("old_bank", 3, 9),
        ("old_gate", 4, "old"),
        ("old_T", 6, "old"),
        ("long", 7, 24),
    ]:
        version = old.copy()
        version[i] = val
        seq.append(("reverse_" + tag, version))
    return seq


def run(sc, i):
    key = dataset_key(sc, i)
    c, y, blocks = development(sc, i)
    a = Audit(c, key)
    rows = []
    cache = {}
    for tag, opts in jobs():
        tic = perf_counter()
        r = a.output(opts)
        h, m = a.scores(r, 24)[:, :, 0].mean(1)
        rows.append(
            dict(
                tag=tag,
                s=name(r["s"]),
                k=r["k"],
                alg=r["alg"],
                q=r["q"],
                c10=r["c10"],
                H=h,
                M=m,
                seconds=perf_counter() - tic,
                **evaluation(r["s"], y, r["y"], c.shape[1], blocks),
            )
        )
    save("swaps", key, rows)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(*map(int, arg.split("_")))
