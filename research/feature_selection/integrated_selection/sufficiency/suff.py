from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import t
from concurrent.futures import ProcessPoolExecutor

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent))
import integrated as I
from structure12 import grids, whole_grid, setting, key
from integrated import (
    old,
    draw,
    labels,
    archive,
    load,
    OUT,
    PILOT,
    MODELS,
    geometry,
    margins,
    chance,
)

R = P / "results"
import tempfile, atexit, shutil, os

if "_PROJECT_CLUSTER_SUFF_CACHE" in os.environ:
    CACHE = Path(os.environ["_PROJECT_CLUSTER_SUFF_CACHE"])
else:
    CACHE = Path(tempfile.mkdtemp(prefix="integrated_sufficiency_"))
    os.environ["_PROJECT_CLUSTER_SUFF_CACHE"] = str(CACHE)
    owner = os.getpid()

    def cleanup():
        if os.getpid() == owner:
            shutil.rmtree(CACHE, ignore_errors=True)

    atexit.register(cleanup)


def seed(i, h, j):
    return 2070000000 + 100000 * i + 10000 * h + 100 * j


def config(i):
    a = archive(i, "native")
    return str(a["alg"]), int(a["k"])


def fresh_job(job):
    i, h, j = job
    path = CACHE / f"{i}-{h}-{j}.npz"
    if path.exists():
        return
    start = time.monotonic()
    _, x, names, *_ = load(i)
    b = seed(i, h, j)
    u = draw(x, names, b, MODELS[h])
    c = old.canonical(u, names)[0]
    panel, _ = grids(c)
    scores = {key(r): (r["H"], r["M"]) for r in panel}
    supp = {k for k, (H, M) in scores.items() if H >= 0.5 and M > 0}
    tab, labs = whole_grid(c, keys=supp or None)
    if supp and not any(r["sil"] > 0 for r in tab):
        more, other = whole_grid(c, keys=set(scores) - supp)
        tab.extend(more)
        labs.update(other)
    for row in tab:
        row["H"], row["M"] = scores[key(row)]
    best = setting(tab)[0]
    cfg = key(best)
    ys = [labs[cfg]]
    for v in range(8):
        pert = old.draw(c, b + 1 + v, MODELS[v // 4])
        ys.append(old.fit(old.exact_matrix(pert, old.atom(c.shape[1])), cfg)[0])
    np.savez_compressed(path, x=u, alg=cfg[0], k=cfg[1], ys=ys, seed=b)
    print(job, cfg, round(time.monotonic() - start, 1), flush=True)


def prepare():
    with ProcessPoolExecutor(2) as pool:
        list(
            pool.map(
                fresh_job,
                [(i, h, j) for i in [19, 5, 7] for j in range(4) for h in range(2)],
            )
        )


from numba import njit

TOL = 1e-12
SMALL = np.array([0.01, 0.02, 0.02])
RANK = {k: v for k, v in I.RANK.items() if k != "loss"}


@njit(cache=True)
def local(F, y, idx, fold, drop):
    n = len(y)
    k = y.max() + 1
    sizes = np.bincount(y, minlength=k)
    L = np.zeros((len(idx), 3))
    for pos in range(len(idx)):
        i = idx[pos]
        g = y[i]
        counts = np.zeros(k)
        sums = np.zeros(k)
        own = np.empty(int(sizes[g]))
        near = np.inf
        for j in range(n):
            if i == j or fold[j] == drop:
                continue
            val = F[i, j]
            near = min(val, near)
            h = y[j]
            if g == h:
                own[int(counts[h])] = val
            counts[h] += 1
            sums[h] += val
        if sizes[g] == 1:
            L[pos, 2] = max(0.0, 0.10 - near)
        elif counts[g] == 0:
            L[pos, :] = np.nan
        else:
            other = np.inf
            for h in range(k):
                if h != g and counts[h] > 0:
                    other = min(other, sums[h] / counts[h])
            if not np.isfinite(other):
                L[pos, :] = np.nan
            else:
                L[pos, 0] = np.quantile(own[: int(counts[g])], 0.90) - near
                L[pos, 1] = max(0.0, sums[g] / counts[g] - other)
    return L


def evidence(p, y, fold):
    cost, v, m = I.signatures(p, y, fold)
    effect = np.abs(v - np.bincount(y)[:, None] / len(y)).sum(0) * 0.5
    effect[m <= 1e-12] = np.nan
    return cost, effect


def attributes(F, z):
    g = geometry(F, z)
    a = margins(F, z)
    g["unjustified"] = float((a <= 0).mean())
    return g, a


def fields(g):
    return {c: g[c] for c in ["q", "c10", "bigq", "worst", "sil", "unjustified"]}


class Context:
    def __init__(self, x, cfg, ys, mult):
        self.x = x
        self.cfg = cfg
        self.y = y = ys[0].astype(int)
        self.bank = I.Bank(x, ys) if len(ys) > 1 else None
        self.mult = mult
        self.F = F = old.exact_matrix(x, old.atom(x.shape[1]))
        self.g, self.a = attributes(F, y)
        self.fold = np.random.default_rng(97831).permutation(len(x)) % 8
        self.p = x / x.sum(1, keepdims=True)
        self.D, self.ev = evidence(self.p, y, self.fold)
        self.L = local(F, y, np.arange(len(y)), self.fold, -1)
        self.iso = (F <= 0.10 + TOL).sum(1) == 1
        self.rare = []
        for h, n in enumerate(np.bincount(y)):
            if n < 2 or n == len(y):
                continue
            ix = np.flatnonzero(y == h)
            if (
                np.all(F[np.ix_(ix, ix)] <= 0.10 + TOL)
                and np.min(F[np.ix_(ix, np.flatnonzero(y != h))]) > 0.10 + TOL
            ):
                self.rare.append(ix)
        self.out = {}

    def fit(self, s, stored=None):
        if s in self.out:
            return self.out[s]
        x, F, y, fold = self.x, self.F, self.y, self.fold
        W = old.exact_matrix(x, s)
        z = stored.astype(int) if stored is not None else old.fit(W, self.cfg)[0]
        assert len(y) == len(z) and np.array_equal(np.unique(z), np.arange(self.cfg[1]))
        m, a = attributes(F, z)
        b = margins(W, z)
        cost, ef = evidence(self.p, z, fold)
        g = self.g
        d = x.shape[1]
        js = I.full(s, d)
        loss = I.maxloss(F, W)
        upper = (
            m["q"]
            - g["q"]
            + t.ppf(1 - 0.05 / self.mult, 7) * np.sqrt(7) * np.std(m["jq"] - g["jq"])
        )
        checks = I.shape_checks(pd.Series(m), pd.Series(g), upper)
        checks["U"] = m["unjustified"] <= g["unjustified"] + 0.02 + TOL
        checks["pair"] = I.witness(F, W, y, self.a > 0.02 + TOL)[0] < 0
        sign = ((a > 0.02 + TOL) & (b <= TOL)) | ((b > 0.02 + TOL) & (a <= TOL))
        checks["sign"] = not sign.any()
        evdrop = self.ev - ef
        checks["party"] = np.all(evdrop <= 0.05 + TOL)
        checks["rare"] = all(
            len(np.unique(z[ix])) == 1 and np.sum(z == z[ix[0]]) == len(ix)
            for ix in self.rare
        )
        wrong = ((self.a > 0.02 + TOL) & ((a <= TOL) | (b <= TOL))) | sign
        bad, repaired = I.assignments(F, W, y, z, self.a)
        assert bad == wrong.sum()
        wrong[repaired] = False
        idx = np.flatnonzero(wrong)
        delta = local(F, z, np.arange(len(y)), fold, -1) - self.L
        harm = (delta > SMALL + TOL).any(1)
        hard = (delta > 0.05 + TOL).any(1)
        concentration = max(
            float((np.bincount(v[harm], minlength=v.max() + 1) / np.bincount(v)).max())
            for v in [y, z]
        )
        checks.update(
            severity=not hard.any(),
            tail=harm.mean() <= 0.05 + TOL,
            group=concentration <= 0.10 + TOL,
            isolate=not np.any(self.iso & harm),
        )
        mild = strong = uncertain = 0
        if len(idx):
            replicate = np.stack(
                [
                    local(F, z, idx, fold, l) - local(F, y, idx, fold, l)
                    for l in range(8)
                ]
            )
            band = (
                t.isf(0.05 / (3 * len(y) * self.mult), 7)
                * np.sqrt(7)
                * replicate.std(0)
            )
            mild = int((delta[idx] + band <= SMALL + TOL).all(1).sum())
            strong = int((delta[idx] - band > SMALL + TOL).any(1).sum())
            uncertain = len(idx) - mild - strong
        checks.update(harm=strong == 0, uncertain=uncertain == 0)
        row = dict(
            mask=old.name(s),
            dim=I.dimension(s, d),
            blocks=I.show(s, d),
            **fields(m),
            diameter=I.diameter(js, self.bank.D if self.bank else self.D),
            candidate_diam=I.diameter(js, cost),
            loss=loss,
            upper=upper,
            cm=len(idx),
            strong=strong,
            small=mild,
            uncertain=uncertain,
            sign=sign.sum(),
            harm=harm.sum(),
            hard=hard.sum(),
            max_harm=delta.max(),
            concentration=concentration,
            party_drop=np.nanmax(evdrop),
            party=int(np.nanargmax(evdrop)) + 1,
            rare=len(self.rare),
            qpath=g["q"] - m["q"] >= 0.01 - TOL and upper < 0,
            cpath=m["c10"] - g["c10"] >= 0.05 - TOL and m["q"] - g["q"] <= 0.01 + TOL,
            ok=all(checks.values()),
            failed=",".join(k for k, v in checks.items() if not v) or "-",
        )
        self.out[s] = row, z, a
        return row, z, a

    def choose(self, r):
        # The former budget filter by information diameter is deliberately bypassed.
        options = sorted(set(self.bank.paths[r].values()))
        rows = pd.DataFrame([self.fit(s)[0] for s in options])
        eligible = rows[rows.ok]
        pool = eligible if len(eligible) else rows
        winner = pool.iloc[I.leximin(pool, RANK)]
        return old.spec(winner["mask"]), bool(winner.ok), options


def inputs(i):
    _, x, names, *_ = load(i)
    ctrl = pd.read_csv(OUT / str(i) / "control.csv").iloc[0]
    return x, names, config(i), int(ctrl.mult)


def anchor(i):
    df = pd.read_csv(OUT / str(i) / "bank.csv", dtype={"mask": str})
    pool = df[
        (df.point_fail == "-")
        & (df.q_status == "within")
        & ~df.failures.str.contains("pair")
    ]
    if pool.empty:
        return ()
    return old.spec(pool.sort_values(["unrepaired", "q", "mask"]).iloc[0]["mask"])


def ref(i):
    x, names, cfg, mult = inputs(i)
    return Context(x, cfg, labels(archive(i, "native")), mult)


def native(i):
    ctx = ref(i)
    s = anchor(i)
    df = pd.read_csv(OUT / str(i) / "bank.csv", dtype={"mask": str})
    compare = pd.read_csv(OUT / "comparison.csv", dtype={"mask": str})
    choices = {old.spec(m) for m in df.loc[df.point_fail == "-", "mask"]}
    extra = compare[(compare.id == i) & (compare.source == "Аудит покрытия")]
    if len(extra):
        choices.add(old.spec(extra.nsmallest(1, "q").iloc[0]["mask"]))
    for m in compare.loc[(compare.id == i) & (compare.default_a18 == True), "mask"]:
        if m != "FULL":
            choices.add(old.spec(m))
    if not s:
        pd.DataFrame([dict(id=i, anchor=False, ok=False, failed="archive")]).to_csv(
            R / f"native{i}.csv", index=False
        )
        return
    r = I.dimension(s, ctx.x.shape[1])
    paths = set(ctx.bank.paths[r].values())
    with np.load(I.A / f"dimensional_selection/results/{i}/labels.npz") as prev:
        for q in sorted(choices | paths):
            ctx.fit(q, prev.get(old.name(q)))
    w, ok, _ = ctx.choose(r)
    rows = []
    for mask, (row, z, a) in ctx.out.items():
        check = df[df["mask"] == row["mask"]]
        if len(check):
            assert row["cm"] == check.unrepaired.iloc[0]
            assert abs(row["q"] - check.q.iloc[0]) < 1e-10
        rows.append(
            dict(id=i, anchor=mask == s, budget=mask in paths, leader=mask == w, **row)
        )
    pd.DataFrame(rows).to_csv(R / f"native{i}.csv", index=False)
    np.savez_compressed(
        CACHE / f"base{i}.npz",
        y=ctx.y,
        anchor=ctx.out[s][1],
        leader=ctx.out[w][1],
        output=ctx.out[w][1] if ok else ctx.y,
        positive=ctx.a > 0,
        homogeneous=ctx.g["groups"][ctx.y, 2] <= 0.10 + TOL,
    )
    print(
        i,
        [
            (a["mask"], a["cm"], a["strong"], a["uncertain"], a["small"], a["failed"])
            for a in rows
            if a["anchor"]
        ],
        flush=True,
    )


def equivalent(left, right):
    _, z, a = left
    _, u, b = right
    k = max(z.max(), u.max()) + 1
    code = z * k + u
    cells = np.bincount(code, minlength=k * k).reshape(k, k)
    both = cells[z, u] - 1
    union = cells.sum(1)[z] + cells.sum(0)[u] - 2 - both
    jac = np.divide(both, union, out=np.ones(len(z)), where=union > 0)
    core = (a > 0.02 + TOL) | (b > 0.02 + TOL)
    same = (
        len(np.unique(z[core])) == len(np.unique(u[core])) == len(np.unique(code[core]))
    )
    return bool(same and jac.min() >= 0.5), float(jac.min()), same


def replay(job):
    i, h, j, fixed = job
    token = f"{i}-{h}-{j}-{int(fixed)}"
    dest = CACHE / f"scores{token}.csv"
    if dest.exists():
        return
    s = anchor(i)
    b = seed(i, h, j) + 50000 * fixed
    x, names, cfg, mult = inputs(i)
    if fixed:
        u = draw(x, names, b, MODELS[h])
        y = old.fit(old.exact_matrix(u, old.atom(x.shape[1])), cfg)[0]
        ys = [y]
    else:
        with np.load(CACHE / f"{i}-{h}-{j}.npz") as raw:
            u = raw["x"]
            ys = raw["ys"]
            cfg = str(raw["alg"]), int(raw["k"])
            assert b == raw["seed"]
    ctx = Context(u, cfg, ys, mult)
    r = I.dimension(s, x.shape[1])
    baseline = dict(
        mask="FULL",
        dim=x.shape[1] - 1,
        ok=True,
        failed="-",
        loss=0,
        diameter=0,
        candidate_diam=0,
        cm=0,
        strong=0,
        uncertain=0,
        small=0,
        harm=0,
        hard=0,
        **fields(ctx.g),
    )
    observations = {"y": (baseline, ctx.y, ctx.a)}
    extra = {}
    if not fixed:
        w, ok, opts = ctx.choose(r)
        lead = ctx.out[w]
        observations.update(leader=lead, output=lead if ok else observations["y"])
    original = ctx.fit(s)
    observations["anchor"] = original
    if not fixed:
        structural, smallest, core = equivalent(original, lead)
        effect = structural and ok and original[0]["ok"]
        extra.update(
            nominated=s in opts,
            exact=w == s,
            structural=structural,
            min_peer=smallest,
            core_same=core,
            effect=effect,
            Qeffect=effect and lead[0]["qpath"] and original[0]["qpath"],
            Ceffect=effect and lead[0]["cpath"] and original[0]["cpath"],
        )
    rows = []
    peers = {}
    with np.load(CACHE / f"base{i}.npz") as base:
        for arm, (row, z, a) in observations.items():
            ar, J, _ = chance(base[arm], z, b)
            peers[arm] = J
            rows.append(
                dict(
                    id=i,
                    model=MODELS[h],
                    rep=j,
                    seed=b,
                    fixed=fixed,
                    arm=arm,
                    alg=cfg[0],
                    k=cfg[1],
                    ari=ar,
                    J=J.mean(),
                    weak=(J < 0.5).mean(),
                    **extra,
                    **row,
                )
            )
    np.savez_compressed(CACHE / f"peers{token}.npz", **peers)
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(token, original[0]["failed"], extra.get("effect"), flush=True)


def jobs(i):
    return [
        (i, h, j, f)
        for f in ([True, False] if i == 19 else [False])
        for j in range(12 if f else 4)
        for h in range(2)
    ]


def tests():
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(replay, [q for i in [19, 5, 7] for q in jobs(i)]))


def read_replays(i):
    data = []
    for _, h, j, f in jobs(i):
        tok = f"{i}-{h}-{j}-{int(f)}"
        data.append(pd.read_csv(CACHE / f"scores{tok}.csv", dtype={"mask": str}))
    return pd.concat(data, ignore_index=True)


def peer_reliable(i, frame):
    output = []
    with np.load(CACHE / f"base{i}.npz") as raw:
        base = {k: raw[k] for k in raw.files}
    x = load(i)[1]
    F = old.exact_matrix(x, old.atom(x.shape[1]))
    support = {base["y"].tobytes(): base["positive"] & base["homogeneous"]}
    for (fixed, arm), a in frame.groupby(["fixed", "arm"]):
        z = base[arm]
        token = z.tobytes()
        if token not in support:
            g, m = attributes(F, z)
            support[token] = (m > 0) & (g["groups"][z, 2] <= 0.10 + TOL)
        flag = support[token].copy()
        for h, model in enumerate(MODELS):
            vals = []
            for j in a[a.model == model].rep:
                with np.load(CACHE / f"peers{i}-{h}-{j}-{int(fixed)}.npz") as v:
                    vals.append(v[arm])
            flag &= np.mean(vals, axis=0) >= 0.50
        output.append(
            dict(
                id=i,
                fixed=fixed,
                arm=arm,
                n=len(x),
                joint=int(flag.sum()),
                joint_share=flag.mean(),
            )
        )
    return output


def tables(ids=PILOT):
    frame = []
    rel = []
    native_rows = []
    for i in ids:
        d = read_replays(i)
        frame.append(d)
        rel += peer_reliable(i, d)
        native_rows.append(pd.read_csv(R / f"native{i}.csv", dtype={"mask": str}))
    allr = pd.concat(frame, ignore_index=True)
    full = allr[allr.arm == "y"].set_index(["id", "fixed", "model", "rep"])
    cols = [
        "ari",
        "J",
        "weak",
        "q",
        "c10",
        "worst",
        "bigq",
        "sil",
        "unjustified",
        "harm",
        "hard",
        "loss",
        "diameter",
        "cm",
        "strong",
        "small",
        "uncertain",
    ]
    rates = []
    paired = []
    summary = []
    for (i, f, model, arm), g in allr.groupby(["id", "fixed", "model", "arm"]):
        b = full.loc[[(i, f, model, j) for j in g.rep]]
        info = dict(id=i, fixed=f, model=model, arm=arm)
        row = dict(
            **info,
            N=len(g),
            k_min=g.k.min(),
            k_max=g.k.max(),
            passes=g.ok.sum(),
            **g[cols].mean().to_dict(),
        )
        if not f and arm == "leader":
            for key1 in ["nominated", "exact", "structural", "effect", "core_same"]:
                row[key1] = int(g[key1].sum())
        summary.append(row)
        if arm != "y":
            for col in cols[:9]:
                diff = g[col].to_numpy() - b[col].to_numpy()
                half = (
                    t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
                )
                paired.append(
                    dict(
                        **info,
                        field=col,
                        delta=diff.mean(),
                        lo=diff.mean() - half,
                        hi=diff.mean() + half,
                    )
                )
        if not f and arm in ["leader", "output"]:
            n = int(pd.read_csv(OUT / str(i) / "control.csv").iloc[0]["dim"]) + 1
            for j in range(n):
                vals = [old.atom(n) if m == "FULL" else old.spec(m) for m in g["mask"]]
                alone = sum((1 << j) in s for s in vals)
                merged = sum(
                    any((v & (1 << j)) and v != (1 << j) for v in s) for s in vals
                )
                rates.append(
                    dict(
                        **info,
                        position=j + 1,
                        alone=alone,
                        merged=merged,
                        omitted=len(g) - alone - merged,
                        N=len(g),
                    )
                )
    frames = {
        "paired": pd.DataFrame(paired),
        "positions": pd.DataFrame(rates),
        "stability": pd.DataFrame(summary),
        "absolute": pd.DataFrame(rel),
        "replays": allr,
        "native": pd.concat(native_rows),
    }
    for dest, o in frames.items():
        o.to_csv(R / (dest + ".csv"), index=False, na_rep="NA")
    return frames


def pilot():
    for i in PILOT:
        native(i)
    prepare()
    tests()
    return tables()


if __name__ == "__main__":
    pilot()
