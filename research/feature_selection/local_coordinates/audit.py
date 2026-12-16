from model import *
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.optimize import linear_sum_assignment
import json

A = ROOT.parent / "hellinger_all"
R = ROOT / "results"
R.mkdir(exist_ok=True)
base = (
    pd.read_csv(A / "results/summary.csv", dtype={"mask": str})
    .query("type=='Дума' and v in [1,2,4]")
    .set_index(["id", "v"])
)
ids = sorted(set(base.index.get_level_values(0)))
FULL = tuple(f.atom(14))
tags = ["M0"] + [mode + str(d) for mode in "GAF" for d in (1, 2, 3)] + ["D", "D+"]


def tv(a, b):
    return abs(a - b).sum(axis=-1) / 2


def parts(n):
    return np.random.default_rng(97831).permutation(n) % 8


def load(i):
    df = pd.read_csv(A / str(i) / "input.csv")
    x = df.iloc[:, 2:].to_numpy()
    with np.load(A / str(i) / "run0.npz") as o:
        return (
            x,
            list(df.columns[2:]),
            tuple(map(int, str(o["fixed"]).split("."))),
            o["ys"][[3, 0, 1]],
            df.iloc[:, :2],
        )


def show(s):
    return " | ".join(
        "+".join(str(j + 1) for j in np.flatnonzero(t)) for t in matrix(s)
    )


def cv(x, s, ys, blind=False, modes="GAF", controls=True):
    n = len(x)
    p = x / x.sum(1, keepdims=True)
    cols = (
        ["M0"]
        + [m + str(j) for m in modes for j in (1, 2, 3)]
        + (["D", "D+"] if controls else [])
    )
    est = {t: np.empty_like(p) for t in cols}
    missing = {t: 0 for t in cols}
    scores = {m: np.full((n, 3), np.nan) for m in modes}
    axes = {}
    add = np.zeros(n, int)
    used = np.zeros(n, int)
    fold = parts(n)
    if blind:
        bx = block_sums(x, s)
    for b in range(8):
        tr = np.flatnonzero(fold != b)
        te = np.flatnonzero(fold == b)
        avg = p[tr].mean(0)
        if blind:
            z, nodes = tree(bx[tr])
            assert np.array_equal(route(bx[tr], nodes), z)
            y = np.empty(n, int)
            y[tr] = z
            y[te] = route(bx[te], nodes)
        else:
            y = ys[0]
        used[te] = y[te]
        for h in np.unique(y[te]):
            tx = tr[y[tr] == h]
            ix = te[y[te] == h]
            if not len(tx):
                for key in cols:
                    if not key.startswith("D"):
                        est[key][ix] = avg
                        missing[key] += len(ix)
                continue
            u = p[tx]
            C = signal(u, x[tx].sum(1))
            est["M0"][ix] = u.mean(0)
            ext, pos = extra(C, s) if "A" in modes else (s, 0)
            add[ix] = pos
            for m in modes:
                blocks = {"G": s, "A": ext, "F": FULL}[m]
                mdl = fit_local(u, C, blocks)
                coords = encode(block_sums(x[ix], blocks), mdl)
                assert np.allclose(coords, (p[ix] - mdl["mu"]) @ mdl["V"], atol=1e-12)
                axes[b, h, m] = mdl["V"]
                scores[m][ix, : coords.shape[1]] = coords
                for d in [1, 2, 3]:
                    est[m + str(d)][ix] = decode(coords, mdl, d)
        if controls:
            for j, key in [(1, "D"), (2, "D+")]:
                for h in np.unique(ys[j, te]):
                    train = tr[ys[j, tr] == h]
                    ix = te[ys[j, te] == h]
                    if not len(train):
                        est[key][ix] = avg
                        missing[key] += len(ix)
                    else:
                        est[key][ix] = p[train].mean(0)
    for t, arr in est.items():
        assert np.isfinite(arr).all() and arr.min() >= 0 and np.allclose(arr.sum(1), 1)
    return dict(
        pred=est, missing=missing, score=scores, axes=axes, extra=add, y=used, fold=fold
    )


def summary(e):
    return dict(
        mae=e.mean(),
        median=np.median(e),
        q95=np.quantile(e, 0.95),
        **{f"c{a}": np.mean(e <= a / 100 + 1e-12) for a in [2, 5, 10, 15]},
    )


def pair(v, fold):
    return np.concatenate([pdist(v[fold == t], "cityblock") / 2 for t in range(8)])


def compare(d0, d):
    de = d - d0
    return dict(
        pairs=len(d),
        true=d0.mean(),
        restored=d.mean(),
        bias=de.mean(),
        pairMAE=abs(de).mean(),
        pair95=np.quantile(abs(de), 0.95),
        corr=np.corrcoef(d0, d)[0, 1],
        p2=np.mean(abs(de) <= 0.02 + 1e-12),
        p5=np.mean(abs(de) <= 0.05 + 1e-12),
    )


def fit_models(i, x, s, y, df):
    p = x / x.sum(1, keepdims=True)
    models = []
    rows = []
    for h in np.unique(y):
        ix = np.flatnonzero(y == h)
        model = new_fit(x[ix], s)
        coord = encode(block_sums(x[ix], s), model)
        models.append(
            dict(
                id=int(i),
                group=int(h + 1),
                **{
                    k: np.asarray(v).tolist()
                    if k != "decoder"
                    else {str(j): a.tolist() for j, a in v.items()}
                    for k, v in model.items()
                },
            )
        )
        z = df.iloc[ix].copy()
        z["id"] = i
        z["group"] = h + 1
        z["available"] = coord.shape[1]
        for j in range(3):
            z["z" + str(j + 1)] = coord[:, j] if j < coord.shape[1] else np.nan
        rows.append(z)
    return models, pd.concat(rows).sort_index()


def raw_results():
    allm = []
    allz = []
    rows = []
    groups = []
    party = []
    individual = []
    extras = []
    for i in ids:
        x, names, s, ys, df = load(i)
        n = len(x)
        p = x / x.sum(1, keepdims=True)
        y = ys[0]
        assert len(y) == base.loc[(i, 4), "n"]
        allmodels, codes = fit_models(i, x, s, y, df)
        allm.extend(allmodels)
        allz.append(codes)
        d0 = pair(p, parts(n))
        for blind in [False, True]:
            out = cv(x, s, ys, blind=blind, controls=not blind)
            stage = "tree" if blind else "labels"
            for tag, v in out["pred"].items():
                m = tag[0]
                b0 = base.loc[(i, 1 if tag == "D" else 2 if tag == "D+" else 4)]
                d = int(tag[1]) if m in "GAF" else 0
                rank = (
                    len(s) - 1 + (out["extra"] > 0).astype(int)
                    if m == "A"
                    else np.full(n, 13 if m == "F" else b0.r)
                )
                count = np.isfinite(out["score"][m][:, :d]).sum(1) if d else np.zeros(n)
                diag = compare(d0, pair(v, out["fold"]))
                e = tv(p, v)
                rows.append(
                    dict(
                        id=i,
                        region=b0.region,
                        stage=stage,
                        tag=tag,
                        n=n,
                        k=int(b0.k) if not blind else np.nan,
                        d=d,
                        used=count.mean(),
                        all_axes=np.mean(count == d),
                        inrank=rank.mean(),
                        maxrank=rank.max(),
                        missing=out["missing"][tag],
                        **summary(e),
                        **diag,
                    )
                )
                for j, name in enumerate(names):
                    diff = v[:, j] - p[:, j]
                    party.append(
                        dict(
                            id=i,
                            stage=stage,
                            tag=tag,
                            pos=j + 1,
                            party=name,
                            mae=abs(diff).mean(),
                            bias=diff.mean(),
                            q95=np.quantile(abs(diff), 0.95),
                            mass=p[:, j].mean(),
                        )
                    )
                if not blind:
                    for h in np.unique(y):
                        a = y == h
                        groups.append(
                            dict(
                                id=i,
                                g=h + 1,
                                n=a.sum(),
                                tag=tag,
                                used=count[a].mean(),
                                **summary(e[a]),
                            )
                        )
                if tag == "M0":
                    it = df.copy()
                    it["id"] = i
                    it["stage"] = stage
                    it["fold"] = out["fold"]
                    it["group"] = y + 1
                it[tag] = e
            individual.append(it)
            if not blind:
                for h in np.unique(y):
                    ix = y == h
                    for b in np.unique(out["fold"][ix]):
                        mask = ix & (out["fold"] == b)
                        extras.append(
                            dict(
                                id=i,
                                g=h + 1,
                                fold=b,
                                pos=out["extra"][mask][0],
                                n=mask.sum(),
                                rank_G=len(s) - 1,
                            )
                        )
        print("CV", i, flush=True)
    assert len(allm) == 62
    with open(R / "G_models.json", "w") as stream:
        json.dump(allm, stream, ensure_ascii=False, allow_nan=False)
    pd.concat(allz).to_csv(R / "G_codes.csv.gz", index=False)
    pd.concat(individual).to_csv(
        R / "oof_errors.csv.gz", index=False, float_format="%.9g"
    )
    for k, obj in [
        ("metrics", rows),
        ("groups", groups),
        ("parties", party),
        ("extra", extras),
    ]:
        pd.DataFrame(obj).to_csv(R / (k + ".csv"), index=False)


def screen():
    df = pd.read_csv(R / "metrics.csv").set_index(["id", "stage", "tag"])
    rows = []
    for i in ids:
        for m in "GAF":
            row = dict(id=i, mode=m)
            for tau in [5, 10]:
                for z in ["labels", "tree", "both"]:
                    target = ["labels", "tree"] if z == "both" else [z]
                    available = [
                        d
                        for d in range(1, 4)
                        if all(
                            df.loc[i, v, m + str(d)][f"c{tau}"] >= 0.95 for v in target
                        )
                    ]
                    row[z + str(tau)] = min(available, default=np.nan)
            row["fresh"] = next(
                (
                    d
                    for d in range(1, 4)
                    if m == "G"
                    and all(
                        df.loc[i, v, m + str(d)].c10 >= 0.95
                        and df.loc[i, v, "M0"].mae - df.loc[i, v, m + str(d)].mae
                        >= 0.01
                        for v in ["labels", "tree"]
                    )
                ),
                np.nan,
            )
            rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(R / "screen.csv", index=False)
    print(data.dropna(subset=["both10"]).to_string(index=False))


if __name__ == "__main__":
    raw_results()
    screen()
