from graph import *
from scipy.stats import spearmanr

OUT = HERE / "results"
N = OUT / "native"


def read(f):
    return pd.read_csv(f, dtype={"s": str, "nominee": str, "structural": str})


def op_name(s, atoms):
    missing = set(atoms) - set(s)
    multi = [v for v in s if v.bit_count() > 1]
    return ("merge" if len(multi) == 1 else "two_merges") if multi else "omit"


def analyze(i):
    f, raw, names, p, z = dataset(i)
    c, ordr = old.canonical(raw, names)
    d = len(names)
    atom = old.atom(d)
    sc = read(N / "screen" / f"{i}.csv")
    a = c[old.panel(len(c), 144)]
    ix = old.panel(len(c), 144)
    hs = scales(len(a))
    sc["pass"] = sc.apply(passes, axis=1)
    sc["relaxed"] = (
        (sc.J >= 0.85) & (sc.q95 <= 0.40) & (sc.q99 <= 0.60) & (sc.local_tv <= 0.025)
    )
    sc["strict"] = (
        (sc.J >= 0.95) & (sc.q95 <= 0.20) & (sc.q99 <= 0.40) & (sc.local_tv <= 0.015)
    )
    v = (
        sc[sc.dim < d - 1]
        .groupby("s", as_index=False)
        .agg(
            dim=("dim", "first"),
            J=("J", "min"),
            q99=("q99", "max"),
            passed=("pass", "all"),
            npass=("pass", "sum"),
            risk=("risk", "first"),
            relaxed=("relaxed", "all"),
            strict=("strict", "all"),
        )
    )
    v["canonical"] = v.s.map(lambda s: old.backmap(old.spec(s), ordr))
    v = v.sort_values(
        ["npass", "dim", "q99", "J", "canonical"],
        ascending=[False, True, True, False, True],
    )
    best = v.iloc[0].s
    saved = read(N / "summary" / f"{i}.csv").iloc[0]
    picked = saved.nominee
    assert (v.passed.any() and best == picked) or (
        not v.passed.any() and picked == old.name(atom)
    )
    sens = []
    for kk, g in sc[sc.dim < d - 1].groupby("h"):
        good = g[g["pass"]].copy()
        good["canonical"] = good.s.map(lambda x: old.backmap(old.spec(x), ordr))
        cand = good.sort_values(
            ["dim", "q99", "J", "canonical"], ascending=[True, True, False, True]
        )
        sens.append(
            dict(
                file=i,
                h=kk,
                eligible=len(good),
                winner=cand.iloc[0].s if len(cand) else old.name(atom),
                joint_eligible=v.passed.sum(),
                relaxed=v.relaxed.sum(),
                strict=v.strict.sum(),
            )
        )
    ge = read(N / "effects" / f"{i}.csv")
    eff = ge.groupby(["s", "h", "model"], as_index=False).agg(
        delta=("delta", "mean"),
        SE=("delta", lambda x: x.std() / np.sqrt(len(x))),
        lambda2=("lambda2", "first"),
    )
    contrast = []
    full = old.name(atom)
    extra_ops = extra(c)
    ops = {**{tuple(x for x in atom if x != j): "omit_one" for j in atom}, **extra_ops}
    desc = lambda b: "+".join(names[k] for k in range(d) if b >> k & 1)
    for (h, m), g in eff.groupby(["h", "model"]):
        lookup = dict(zip(g.s, g.delta))
        J = dict(zip(sc[sc.h == h].s, sc[sc.h == h].J))
        for op, kind in ops.items():
            s = old.name(old.remap(op, ordr))
            pieces = []
            bits = set(atom)
            if kind == "omit_pair":
                pieces = [tuple(sorted(bits - {j})) for j in bits - set(op)]
            if kind == "two_merges":
                pieces = [
                    tuple(sorted({v for v in bits if not v & b} | {b}))
                    for b in op
                    if b.bit_count() > 1
                ]
            parts = [old.name(old.remap(piece, ordr)) for piece in pieces]
            masks = [b for b in old.spec(s) if b.bit_count() > 1]
            missing = (1 << d) - 1 - sum(old.spec(s))
            contrast.append(
                dict(
                    file=i,
                    h=h,
                    model=m,
                    s=s,
                    operation=kind,
                    features=" / ".join(
                        desc(b) for b in masks + ([missing] if missing else [])
                    ),
                    J=J[s],
                    delta=lookup[s],
                    interaction=lookup[s] - sum(lookup[b] for b in parts)
                    if parts
                    else np.nan,
                    joint_only=bool(
                        parts
                        and lookup[s] > 0.02
                        and all(lookup[b] <= 0.02 for b in parts)
                    ),
                    lambda2=float(g[g.s == s].lambda2.iloc[0]),
                )
            )
    F = pack(a, atom)
    B = pack(a, old.backmap(old.spec(best), ordr))
    worst = []
    latent = []
    links = []
    W = graph_matrix(F[1], 10)
    degree = np.asarray(W.sum(1)).ravel()
    props = a / a.sum(1, keepdims=True)
    xc = props - np.average(props, axis=0, weights=degree)
    den = (degree[:, None] * xc**2).sum(0)
    lap = np.divide(
        (xc * (degree[:, None] * xc - W @ xc)).sum(0),
        den,
        out=np.ones(d),
        where=den > 0,
    )

    def merge(vv):
        j, k = np.argsort(vv, kind="stable")[:2]
        x, y = 1 << int(j), 1 << int(k)
        return old.name(old.remap(tuple(sorted(set(atom) - {x, y} | {x + y})), ordr))

    nom = {
        "mean": merge(props.mean(0)),
        "variance": merge(props.var(0)),
        "laplacian": merge(-lap),
        "risk": v.sort_values(["risk", "canonical"]).iloc[0].s,
        "local": picked,
        "closest": best,
        "full": full,
    }
    if i < 200:
        am = (
            pd.read_csv(
                HERE.parent / "v12_feature_trials/tables/Сводка 20.csv",
                dtype={"состав A": str},
            )
            .set_index("ID")
            .loc[i, "состав A"]
        )
    else:
        geometric = old.Pipeline(raw, names)
        am = old.name(geometric.external(geometric.run(assignments_only=True)["A"][0]))
    nom["A"] = am
    nominations = []
    for arm, s in nom.items():
        bits = old.spec(s)
        missing = ((1 << d) - 1) ^ sum(bits)
        feature = lambda b: " + ".join(names[j] for j in range(d) if b >> j & 1)
        nominations.append(
            dict(
                file=i,
                arm=arm,
                proposal=s,
                dimension=old.coords(bits, d),
                retained=" | ".join(feature(b) for b in bits if b.bit_count() == 1),
                merged=" | ".join(feature(b) for b in bits if b.bit_count() > 1),
                omitted=feature(missing),
            )
        )
    for arm, s in nom.items():
        if p is not None:
            pr = np.column_stack(
                [p[:, [j for j in range(d) if b >> j & 1]].sum(1) for b in old.spec(s)]
            )
            tv = pdist(p, "cityblock") / 2
            v2 = pdist(pr, "cityblock") / 2
            u, w = np.triu_indices(len(c), 1)
            scen = (i - 200) // 4
            pairs = {"все": tv > 1e-12}
            if scen in (3, 4, 5, 8):
                pairs["внутри семейства"] = (z[u] // 2 == z[w] // 2) & (
                    z[u] % 2 != z[w] % 2
                )
            if scen == 5:
                pairs["другая ось"] = (z[u] // 2 != z[w] // 2) & (z[u] % 2 == z[w] % 2)
            for axis, mask in pairs.items():
                if mask.any():
                    latent.append(
                        dict(
                            file=i,
                            arm=arm,
                            s=s,
                            axis=axis,
                            retention=(v2[mask] / tv[mask]).mean(),
                            loss=(tv[mask] - v2[mask]).max(),
                        )
                    )
        candidate_files = list((N / "cluster").glob(f"*/B_candidates/{i:02}.csv"))
        for path in sorted(candidate_files, key=lambda path: path.parts[-3] != arm):
            if path.parts[-3] == "B0":
                continue
            cand = read(path)
            sel = cand[cand.s == s]
            if len(sel):
                for r in sel.to_dict("records"):
                    links.append(
                        dict(
                            file=i,
                            arm=arm,
                            relative_NI=bool(
                                r["cluster"]
                                and r["status"] == "NI"
                                and r["H"] >= 0.5
                                and r["M"] > 0
                            ),
                            Q_gain=r["q_upper"] < -old.v.eps(saved.base_Q),
                            base_Q=saved.base_Q,
                            **r,
                        )
                    )
                break
    for h in hs:
        loss = 1 - jac(F[1], B[1], h)
        for m_idx, m in enumerate(("hyper", "multi")):
            ref = np.mean(
                [
                    jac(
                        F[1],
                        fast(old.draw(a, 94000000 + 100 * m_idx + j, m), atom, max(hs)),
                        h,
                    )
                    for j in range(3)
                ],
                axis=0,
            )
            for j in np.argsort(-loss, kind="stable")[:5]:
                worst.append(
                    dict(
                        file=i,
                        s=best,
                        h=h,
                        model=m,
                        source_line=f.iloc[ix[j]].source_line,
                        uik=f.iloc[ix[j]].uik,
                        loss=loss[j],
                        baseline_J=ref[j],
                        mean_baseline_J=ref.mean(),
                    )
                )
    return sens, contrast, worst, latent, links, nominations
