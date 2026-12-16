"""Final matched comparisons, using the original Coordinates engine."""

from pathlib import Path
import sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "local_coordinates"))
from stability import matching, coords
from audit import *

out = P / "results"
out.mkdir(exist_ok=True)
old = (
    pd.read_csv(R / "trials.csv")
    .query("phase=='fresh' and tag in ['G3','M0']")
    .set_index(["id", "state", "tag", "model", "rep"])
)
old_domains = set(old.reset_index().query("tag=='G3'").id)
original = pd.read_csv(R / "metrics.csv").set_index(["id", "stage", "tag"])
names14 = load(1)[1]
reg = {i: base.loc[i, 4].region for i in ids}
reg[0] = "Все УИК"
parties = "КПРФ|Зелёные|ЛДПР|Новые люди|Единая Россия|СРЗП|Яблоко|Партия роста|РПСС|Коммунисты России|Гражданская платформа|Зелёная альтернатива|Родина|Партия пенсионеров".split(
    "|"
)


def evaluate(x, s, y, blind=False):
    return cv(x, s, y[None, :], blind=blind, modes="G", controls=False)


def datasets():
    configs = []
    plan = []
    for i in ids:
        raw, names, s, ys, df = load(i)
        assert names == names14
        y = ys[0]
        n = len(y)
        k = int(y.max() + 1)
        g = json.loads((R / "G_models.json").read_text())
        ranks = [len(w["eig"]) for w in g if w["id"] == i]
        assert k == len(ranks)
        configs.append(
            dict(
                id=i,
                region=reg[i],
                n=n,
                k=k,
                r=len(s) - 1,
                blocks=show(s),
                bits=int(np.ceil(np.log2(k))),
                X3=56,
                G3=14 * (k + sum(ranks)),
                M0=14 * k,
                rank3=sum(r == 3 for r in ranks),
                avgd=np.average(ranks, weights=np.bincount(y)),
            )
        )
        ref = {}
        for j in range(9):
            seed = 0
            h, r = divmod(j - 1, 4)
            mode = "O" if not j else "HM"[h]
            if j:
                seed = (
                    int(old.loc[(i, "fixed", "G3", mode, r), "seed"])
                    if i in old_domains
                    else 1964000000 + 10000 * i + 10 * h + r
                )
                plan.append(
                    dict(
                        id=i,
                        model=mode,
                        rep=r + 1,
                        seed=seed,
                        source="Coordinates" if i in old_domains else "new",
                    )
                )
                x = f.data_draw(raw, names, seed, ("hyper", "multi")[h])
                z = tree(block_sums(x, s))[0]
            else:
                x = raw
                z = y
            p = x / x.sum(1, keepdims=True)
            d0 = pair(p, parts(n))
            for state, labs in [("X", np.zeros(n, int)), ("FIX", y), ("CV", z)] + (
                [("REFIT", z)] if j else []
            ):
                v = evaluate(x, s, labs, state == "CV")
                if not j:
                    ref[state] = v
                ref0 = ref["FIX" if state == "REFIT" else state]
                stability = {}
                if j and state != "CV":
                    mp = matching(ref0["y"], v["y"])
                    stability = coords(ref0, v, "G", mp)
                if state == "REFIT":
                    ari, J, _ = (
                        f.chance(y, z, 114500 + r)
                        if i not in old_domains
                        else (None, None, None)
                    )
                    cached = (
                        old.loc[(i, "rebuild", "G3", mode, r)]
                        if i in old_domains
                        else None
                    )
                    macro.append(
                        dict(
                            id=i,
                            model=mode,
                            rep=r + 1,
                            k0=k,
                            k=z.max() + 1,
                            ari=cached.ari if cached is not None else ari,
                            J=cached.J if cached is not None else J.mean(),
                            same=(mp[y] == z).mean(),
                        )
                    )
                for t in ["G3"] if state == "X" else ["G3", "M0"]:
                    tag = "X3" if state == "X" else t
                    key = dict(
                        id=i, model=mode, rep=r + 1 if j else 0, state=state, tag=tag
                    )
                    a = v["pred"][t]
                    diff = a - p
                    err = tv(a, p)
                    pe = pair(a, v["fold"]) - d0
                    drift = tv(a, ref0["pred"][t]) if j else None
                    row = record(
                        key, diff, err, drift, len(pe), abs(pe).mean(), pe.mean()
                    )
                    if state != "X" and (not j or i in old_domains):
                        cached = (
                            old.loc[
                                (
                                    i,
                                    dict(CV="blind", FIX="fixed", REFIT="rebuild")[
                                        state
                                    ],
                                    t,
                                    mode,
                                    r,
                                )
                            ]
                            if j
                            else original.loc[
                                (i, "tree" if state == "CV" else "labels", t)
                            ]
                        )
                        for m in ["mae", "median", "q95", "c2", "c5", "c10", "c15"] + (
                            [] if j else ["pairMAE", "bias"]
                        ):
                            assert abs(cached[m] - row[m]) < 1e-10, (
                                key,
                                m,
                                cached[m],
                                row[m],
                            )
                            row[m] = cached[m]
                    if j and t == "G3":
                        for d, sc in stability.items():
                            if i in old_domains and state != "X" and d == 3:
                                for m in sc:
                                    assert np.isclose(sc[m], cached[m], equal_nan=True)
                                    sc[m] = cached[m]
                            axes.append(dict(**key, axis=d, n=n, **sc))
                    pool.setdefault((mode, key["rep"], state, tag), []).append(
                        (diff, err, drift, row)
                    )
            del d0
        print("ID", i, flush=True)
    assert len(set(q["seed"] for q in plan)) == 96 and len(old_domains) == 3
    for k, rec in pool.items():
        key = dict(zip(["model", "rep", "state", "tag"], k), id=0)
        a, b, d, rows = zip(*rec)
        weights = [w["pairs"] for w in rows]
        record(
            key,
            np.concatenate(a),
            np.concatenate(b),
            np.concatenate(d) if k[0] != "O" else None,
            sum(weights),
            *[
                np.average([w[t] for w in rows], weights=weights)
                for t in ("pairMAE", "bias")
            ],
        )
    for name, data in [
        ("metrics", metrics),
        ("party", party),
        ("axes", axes),
        ("macro", macro),
        ("config", configs),
        ("plan", plan),
    ]:
        pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False)


def record(key, diff, err, drift, pairs, pairMAE, bias):
    row = dict(
        **key,
        n=len(err),
        **summary(err),
        hit=int((err <= 0.1 + 1e-12).sum()),
        pairs=pairs,
        pairMAE=pairMAE,
        bias=bias,
        drift=drift.mean() if drift is not None else np.nan,
    )
    metrics.append(row)
    for j, name in enumerate(parties):
        e = diff[:, j]
        party.append(
            dict(
                **key,
                pos=j + 1,
                party=name,
                mae=abs(e).mean(),
                bias=e.mean(),
                q95=np.quantile(abs(e), 0.95),
            )
        )
    return row


if __name__ == "__main__":
    pool = {}
    metrics = []
    party = []
    macro = []
    axes = []
    datasets()
