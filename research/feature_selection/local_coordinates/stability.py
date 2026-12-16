"""Re-estimate encoders and decoders on each draw. Label matching is descriptive only."""

from audit import *


def matching(y, z):
    a, b = np.bincount(y), np.bincount(z)
    tab = np.bincount(len(b) * y + z, minlength=len(a) * len(b)).reshape(len(a), len(b))
    sa, sb = linear_sum_assignment(-tab / (a[:, None] + b[None, :] - tab))
    match = np.full(len(a), -1)
    for h, l in zip(sa, sb):
        if tab[h, l] > 0:
            match[h] = l
    return match


def coords(o, v, mode, match):
    n = len(o["y"])
    cos = np.full((n, 3), np.nan)
    new = cos.copy()
    sub = cos.copy()
    for (b, h, m), U in o["axes"].items():
        if m != mode:
            continue
        l = match[h]
        V = v["axes"].get((b, l, m))
        if V is None:
            continue
        ix = (o["fold"] == b) & (o["y"] == h) & (v["y"] == l)
        for k in range(min(U.shape[1], V.shape[1])):
            z = U[:, k] @ V[:, k]
            cos[ix, k] = abs(z)
            new[ix, k] = v["score"][m][ix, k] * (1 if z >= 0 else -1)
            sub[ix, k] = np.sum((U[:, : k + 1].T @ V[:, : k + 1]) ** 2) / (k + 1)
    ans = {}
    for k in range(3):
        ok = np.isfinite(new[:, k])
        u = o["score"][mode][ok, k]
        z = new[ok, k]
        ans[k + 1] = dict(
            aligned=ok.mean(),
            cos=np.mean(cos[ok, k]) if len(u) else np.nan,
            overlap=np.mean(sub[ok, k]) if len(u) else np.nan,
            scoreR=np.corrcoef(u, z)[0, 1]
            if len(u) > 1 and u.std() * z.std() > 0
            else np.nan,
            scoreMAE=np.mean(abs(u - z)) if len(u) else np.nan,
        )
    return ans


def campaign(i, selected):
    raw, names, s, ys, df = load(i)
    o = cv(raw, s, ys)
    rows = []
    for phase in ["archive"] + (["fresh"] if selected else []):
        fresh = phase == "fresh"
        active = ["M0", "G" + str(selected)] if fresh else tags
        for j in range(1, 9):
            h, r = divmod(j - 1, 4)
            if fresh:
                seed = 1913000000 + 10000 * i + 10 * h + r
            else:
                with np.load(A / str(i) / f"run{j}.npz") as prev:
                    seed = int(prev["seed"])
                    zy = prev["ys"][[3, 0, 1]]
            rawb = f.data_draw(raw, names, seed, ("hyper", "multi")[h])
            p = rawb / rawb.sum(1, keepdims=True)
            if fresh:
                labels = tree(block_sums(rawb, s))[0]
                zy = labels[None, :]
            for state in ["fixed", "rebuild"] + (["blind"] if fresh else []):
                blind = state == "blind"
                y = ys if state == "fixed" else zy
                cvb = cv(
                    rawb,
                    s,
                    y,
                    blind=blind,
                    modes="G" if fresh else "GAF",
                    controls=not fresh,
                )
                aux = {}
                if not blind:
                    for m, idx in [("H", 0)] + ([] if fresh else [("D", 1), ("D+", 2)]):
                        a = ys[idx]
                        b = y[idx]
                        map0 = matching(a, b)
                        ari, J, _ = (
                            f.chance(a, b, 114500 + r)
                            if state != "fixed"
                            else (np.nan, np.array([np.nan]), None)
                        )
                        aux[m] = dict(
                            ari=ari,
                            J=J.mean(),
                            same=np.mean(map0[a] == b),
                            k=int(b.max() + 1),
                        )
                        if m == "H":
                            for key in "G" if fresh else "GAF":
                                aux[key] = coords(o, cvb, key, map0)
                for tag in active:
                    pred = cvb["pred"][tag]
                    row = dict(
                        id=i,
                        phase=phase,
                        state=state,
                        tag=tag,
                        model="HM"[h],
                        rep=r,
                        seed=seed,
                        **summary(tv(p, pred)),
                    )
                    if not blind:
                        row.update(aux[tag if tag.startswith("D") else "H"])
                        if tag[0] in "GAF":
                            row.update(aux[tag[0]][int(tag[1])])
                        move = tv(pred, o["pred"][tag])
                        row.update(
                            drift=move.mean(),
                            drift95=np.quantile(move, 0.95),
                            vs_initial=tv(pred, raw / raw.sum(1, keepdims=True)).mean(),
                        )
                    rows.append(row)
    return rows


if __name__ == "__main__":
    use = (
        pd.read_csv(R / "screen.csv")
        .dropna(subset=["fresh"])
        .set_index("id")
        .fresh.astype(int)
        .to_dict()
    )
    rows = []
    for i in ids:
        rows.extend(campaign(i, use.get(i)))
        print(i, use.get(i), flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(R / "trials.csv", index=False)
    m = (
        t.drop(columns=["rep", "seed"])
        .groupby(["id", "phase", "state", "tag", "model"])
        .mean()
        .reset_index()
    )
    m.to_csv(R / "stability.csv", index=False)
    print(
        m.query("phase=='fresh' and state=='rebuild' and tag!='M0'")[
            ["id", "tag", "model", "mae", "c10", "cos", "scoreR", "drift"]
        ]
        .round(4)
        .to_string(index=False)
    )
