"""Run from research/feature_selection in Project_cluster. No regional masks."""

from pathlib import Path
import sys
from itertools import combinations
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import t

HERE = Path(__file__).resolve().parent
A = HERE.parent
sys.path[:0] = [str(A / "dimensional_selection"), str(A / "thesis_final")]
from selector import signatures
from dimension_fit import (
    load,
    old,
    real_dir,
    chance,
    margins,
    geometry,
    assignments,
    witness,
    leximin,
    budgets,
    maxloss,
    shape_checks,
    dimension,
    IDS,
    setting,
    key,
)
from expand import family_size
from certification import ga1_test

MODELS = ["hyper", "multi"]
LIMIT = 0.05 + 1e-12
PILOT = (5, 7, 19)
OUT = HERE / "results"
EPS = old.v.eps
RANK = {"q": 1, "c10": -1, "worst": 1, "sil": -1, "unjustified": 1, "loss": 1}


@lru_cache(None)
def positions(b):
    return [j for j in range(b.bit_length()) if b >> j & 1]


def full(s, d):
    other = (1 << d) - 1 - sum(s)
    return tuple(sorted(s + (other,) if other else s))


def show(s, d):
    def code(b):
        return "+".join(str(j + 1) for j in positions(b))

    return " | ".join(code(b) for b in s)


def join(s, r, d):
    # Connected components of the union of two equivalence relations.
    groups = list(full(s, d))
    for block in full(r, d):
        touched = [b for b in groups if b & block]
        groups = [b for b in groups if not b & block] + [sum(touched)]
    return tuple(sorted(groups))


def diameter(s, D):
    return max(
        (D[j, h] for b in s for j, h in combinations(positions(b), 2)), default=0.0
    )


class Bank:
    def __init__(self, x, labels):
        self.p = p = x / x.sum(1, keepdims=True)
        self.d = p.shape[1]
        self.fold = np.random.default_rng(97831).permutation(len(p)) % 8
        costs = []
        effects = []
        info = []
        views = []
        for y in labels:
            c, v, m = signatures(p, y, self.fold)
            c[m <= 1e-12, :] = np.inf
            c[:, m <= 1e-12] = np.inf
            prior = np.bincount(y)[:, None] / len(y)
            costs.append(c)
            effects.append(abs(v - prior).sum(0) / 2)
            info.append(m * rel_entr(v, prior).sum(0))
            views.append(v * m)
        self.single = costs[0]
        self.D = np.max(costs, axis=0)
        self.effect = np.array(effects)
        self.info = np.array(info)
        self.m = m
        self.views = np.vstack(views)
        self.starts = np.cumsum([0] + [len(v) for v in views[:-1]])
        self.paths = {}
        self.generate()

    def generate(self):
        d = self.d

        @lru_cache(None)
        def block(b):
            ix = positions(b)
            if len(ix) == 1:
                return (0.0, np.zeros(len(self.starts)))
            u = self.views[:, ix]
            avg = u.sum(1, keepdims=True) / max(self.m[ix].sum(), 1e-300)
            loss = rel_entr(u, avg * self.m[ix]).sum(1)
            return diameter((b,), self.D), np.add.reduceat(loss, self.starts)

        def score(s):
            pairs = [block(b) for b in full(s, d)]
            return max(x[0] for x in pairs), float(np.max(sum(x[1] for x in pairs)))

        order = sorted(
            range(d),
            key=lambda j: (-self.effect[:, j].max(), -self.info[:, j].max(), j),
        )
        beam = [tuple(1 << j for j in range(d))]
        self.screen = []
        for r in range(d - 2, 0, -1):
            children = {
                tuple(sorted((set(s) - {a, b}) | {a + b}))
                for s in beam
                for a, b in combinations(s, 2)
            }
            values = {s: score(s) for s in children}
            p = min(children, key=lambda s: (*values[s], s))
            q = min(children, key=lambda s: (*values[s][::-1], s))
            beam = sorted({p, q})
            self.screen.append(
                dict(
                    dim=r,
                    generated=len(children),
                    single=sum(diameter(s, self.single) <= LIMIT for s in children),
                    panel=sum(v[0] <= LIMIT for v in values.values()),
                )
            )
            direct = tuple(sorted(1 << j for j in order[:r]))
            self.paths[r] = {"diameter": p, "information": q, "direct": direct}
        self.bank = {}
        for r, methods in self.paths.items():
            for method, s in methods.items():
                a, b = score(s)
                if r not in budgets(d) and a > LIMIT:
                    continue
                rec = self.bank.setdefault(
                    s,
                    dict(
                        dim=r,
                        diam=a,
                        js=b,
                        one_diam=diameter(full(s, d), self.single),
                        sources=[],
                    ),
                )
                rec["sources"].append(method)
                assert dimension(s, d) == r
        block.cache_clear()

    def equivalent(self, other, s, r):
        common = join(s, r, self.d)
        return max(diameter(common, self.D), diameter(common, other.D)) <= LIMIT


def draw(x, names, seed, model):
    c, o = old.canonical(x, names)
    return old.draw(c, int(seed), model)[:, np.argsort(o)]


def archive(i, tag):
    with np.load(A / f"stable_links/results/{i}/ensemble/{tag}.npz") as f:
        return {k: f[k] for k in f.files}


def labels(a):
    return [a["y"].astype(int), *a["members"].astype(int)]


def reopen(i, x, names, bank, y, core):
    details = []
    rates = []
    peers = []
    for model in MODELS:
        js = []
        counts = {}
        for j in range(4, 16):
            a = archive(i, f"{model}_{j}")
            x1 = draw(x, names, a["outer"], model)
            u = Bank(x1, labels(a))
            ar, peer, _ = chance(y, labels(a)[0], 114500 + j)
            js.append(peer)
            for s, row in bank.bank.items():
                r = row["dim"]
                options = [q for q in u.bank if u.bank[q]["dim"] == r]
                exact = s in options
                alt = any(q != s and bank.equivalent(u, s, q) for q in options)
                details.append(
                    dict(
                        id=i,
                        model=model,
                        rep=j,
                        alg=str(a["alg"]),
                        k=int(a["k"]),
                        mask=old.name(s),
                        dim=r,
                        exact=exact,
                        alternative=alt,
                        either=exact or alt,
                        control_ari=ar,
                        control_J=peer.mean(),
                    )
                )
                for method in row["sources"]:
                    dest = u.paths[r][method]
                    counts.setdefault((method, r), []).append(
                        [int(1 << l in dest) for l in range(bank.d)]
                    )
        for (method, r), c in counts.items():
            for h, val in enumerate(np.sum(c, axis=0)):
                rates.append(
                    dict(
                        id=i,
                        model=model,
                        method=method,
                        dim=r,
                        position=h + 1,
                        single_count=val,
                    )
                )
        peers.append(np.mean(js, axis=0))
    return pd.DataFrame(details), pd.DataFrame(rates), np.array(peers)


def robust(grid, cfg, F, y, core):
    def radius(a):
        return min(a.H - 0.5, a.M)

    a = grid[(grid.alg == cfg[0]) & (grid.k == cfg[1])].iloc[0]

    def match(b):
        return (
            b.H >= 0.5
            and b.M > 0
            and b.sil > 0
            and all(
                b[h] >= a[h] - 0.02 - 1e-12
                for h in ["H", "M", "sil", "c10", "c15", "c20"]
            )
            and all(
                b[h] >= 0.90 - 1e-12 or a[h] < 0.90 - 1e-12
                for h in ["c10", "c15", "c20"]
            )
            and all(b[h] <= a[h] + EPS(a[h]) + 1e-12 for h in ["q", "worst", "bigq"])
        )

    options = [b for _, b in grid.iterrows() if match(b)]
    b = max([a] + options, key=radius)
    result = dict(
        radius=radius(a),
        eligible=len(options),
        best_radius=radius(b),
        best_alg=b.alg,
        best_k=int(b.k),
        credible=False,
    )
    if radius(b) - radius(a) >= 0.02 - 1e-12:
        z = old.fit(F, (b.alg, int(b.k)))[0]
        harm, rescue = assignments(F, F, y, z, core)
        result.update(
            unrepaired=harm - len(rescue),
            credible=harm == len(rescue)
            and np.mean(margins(F, z) <= 0) <= np.mean(core <= 0) + 0.02,
        )
    return result


def compare(x, y, cfg, F, g, core, bank, mult, stored=None):
    rows = []
    nominees = {}
    for s, record in bank.bank.items():
        name = old.name(s)
        W = old.exact_matrix(x, s)
        z = (
            stored[name].astype(int)
            if stored is not None and name in stored
            else old.fit(W, cfg)[0]
        )
        assert len(z) == len(y) and len(np.unique(z)) == cfg[1]
        m = geometry(F, z)
        gap = margins(F, z)
        D = signatures(bank.p, z, bank.fold)[0]
        cand = diameter(full(s, bank.d), D)
        loss = maxloss(F, W)
        delta = m["q"] - g["q"]
        band = t.ppf(1 - 0.05 / mult, 7) * np.sqrt(7) * np.std(m["jq"] - g["jq"])
        checks = shape_checks(pd.Series(m), pd.Series(g), delta + band)
        u = (gap <= 0).mean()
        checks.update(U=u <= (core <= 0).mean() + 0.02 + 1e-12)
        failed = [v for v in checks if not checks[v] and v != "Q_bound"]
        if delta > EPS(g["q"]) + 1e-12:
            failed.append("Q")
        ix, _ = witness(F, W, y, core > 0.02 + 1e-12)
        lost, repaired = assignments(F, W, y, z, core)
        checks.update(
            panel=record["diam"] <= LIMIT,
            candidate=cand <= LIMIT,
            pair=ix < 0,
            individual=lost == len(repaired),
        )
        ok = all(checks.values())
        if ok:
            nominees[s] = z
        rows.append(
            dict(
                mask=name,
                blocks=show(s, bank.d),
                **{k: v for k, v in record.items() if k != "sources"},
                methods="|".join(record["sources"]),
                candidate_diam=cand,
                alg=cfg[0],
                k=cfg[1],
                loss=loss,
                GA1=ga1_test(x, s)["ga1"] if loss <= 0.02 + 1e-12 else False,
                **{h: m[h] for h in ("q", "c10", "worst", "sil", "bigq")},
                unjustified=u,
                nonpositive=int((gap <= 0).sum()),
                unrepaired=lost - len(repaired),
                point_fail=",".join(failed) or "-",
                q_upper=delta + band,
                q_status=(
                    "worse"
                    if delta > EPS(g["q"]) + 1e-12
                    else "uncertain"
                    if not checks["Q_bound"]
                    else "within"
                ),
                failures=",".join(k for k, v in checks.items() if not v) or "-",
                native_ok=ok,
                reused=stored is not None and name in stored,
            )
        )
        del W
    df = pd.DataFrame(rows)
    df["winner"] = False
    for _, part in df.groupby("dim"):
        df.loc[part.index[leximin(part, RANK)], "winner"] = True
    return df, nominees


def study(i):
    if i not in IDS:
        raise ValueError(i)
    dest = OUT / str(i)
    dest.mkdir(exist_ok=True, parents=True)
    f, x, names, *_ = load(i)
    x = old.validate(x)
    a = archive(i, "native")
    np.testing.assert_array_equal(f.source_line, a["source_line"])
    cfg = str(a["alg"]), int(a["k"])
    y = labels(a)[0]
    grid = pd.read_csv(real_dir(i) / f"grid/{i:02}.csv")
    assert key(setting(grid.to_dict("records"))[0]) == cfg
    F = old.exact_matrix(x, old.atom(x.shape[1]))
    core = margins(F, y)
    g = geometry(F, y)
    target = grid.loc[(grid.alg == cfg[0]) & (grid.k == cfg[1])].iloc[0]
    for h in ["q", "c10", "sil", "worst", "bigq"]:
        assert abs(target[h] - g[h]) < 1e-10
    policy = robust(grid, cfg, F, y, core)
    bank = Bank(x, labels(a))
    print(i, cfg, len(bank.bank), policy, flush=True)
    mult = max(
        len(bank.bank),
        len(pd.read_csv(A / f"cm1_expanded/results/{i}/coverage.csv")),
        family_size(4) if x.shape[1] == 4 else 4,
    )
    with np.load(A / f"dimensional_selection/results/{i}/labels.npz") as prev:
        np.testing.assert_array_equal(y, prev["FULL"])
        df, nominees = compare(x, y, cfg, F, g, core, bank, mult, prev)
    det, freq, peers = reopen(i, x, names, bank, y, core)
    for model in MODELS:
        part = det[det.model == model]
        for c in ("exact", "alternative", "either"):
            df[model + "_" + c] = df["mask"].map(part.groupby("mask")[c].sum())
    df["prospective"] = df.native_ok & (df.hyper_exact >= 9) & (df.multi_exact >= 9)
    df["id"] = i
    joint = (g["groups"][y, 2] <= 0.10 + 1e-12) & (core > 0) & (peers.min(0) >= 0.50)
    ref = dict(
        id=i,
        n=len(x),
        alg=cfg[0],
        k=cfg[1],
        dim=x.shape[1] - 1,
        **{h: g[h] for h in ["q", "worst", "bigq", "sil", "c10"]},
        unjustified=(core <= 0).mean(),
        positive=(core > 0).sum(),
        joint_upper=joint.mean(),
        joint_n=joint.sum(),
        mult=mult,
        **policy,
    )
    for j, m in enumerate(MODELS):
        d = det[det.model == m].drop_duplicates("rep")
        ref.update(
            {
                m + "_ari": d.control_ari.mean(),
                m + "_J": d.control_J.mean(),
                m + "_config": int(((d.alg == cfg[0]) & (d.k == cfg[1])).sum()),
            }
        )
    info = pd.DataFrame(
        dict(
            position=np.arange(len(names)) + 1,
            feature=names,
            mass=bank.m,
            tv_low=bank.effect.min(0),
            tv_high=bank.effect.max(0),
            info_low=bank.info.min(0),
            info_high=bank.info.max(0),
            closest=bank.D.argmin(1) + 1,
            min_diameter=bank.D.min(1),
        )
    )
    for table, file in [
        (pd.DataFrame([ref]), "control"),
        (df, "bank"),
        (info, "features"),
        (det, "rediscovery"),
        (freq, "positions"),
        (pd.DataFrame(bank.screen), "search"),
    ]:
        table.to_csv(dest / (file + ".csv"), index=False, na_rep="NA")
    print(i, "eligible:", len(nominees), "promising:", sum(df.prospective), flush=True)
    return ref, df
