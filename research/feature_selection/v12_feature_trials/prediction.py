"""Agreement of nomination scores with screened, confirmed and latent endpoints."""

from common_fs import *
from runpy import run_path

# The historical v10 engine already owns the import name experiments.
prepare = run_path(str(ROOT / "experiments.py"))["prepare"]
from scipy.stats import spearmanr


def corr(a, b):
    valid = a.notna() & b.notna()
    return (
        spearmanr(a[valid], b[valid]).statistic
        if valid.sum() > 1 and min(np.ptp(a[valid]), np.ptp(b[valid])) > 1e-12
        else np.nan
    )


def latent(c, p, s):
    n = c.sum(1)
    tr, va = np.array_split(np.random.default_rng(240031).permutation(len(c)), 2)
    va = va[n[va] > 1]
    obs = c / c.sum(1, keepdims=True)
    mu = obs[tr].mean(0)
    q = p[va]
    d = p.shape[1]
    missing = ((1 << d) - 1) ^ sum(s)
    T = np.zeros((d, d))
    for b in list(s) + ([missing] if missing else []):
        idx = [j for j in range(d) if b >> j & 1]
        w = mu[idx]
        w = w / w.sum() if w.sum() else np.full(len(idx), 1 / len(idx))
        T[np.ix_(idx, idx)] = w[:, None]
    restored = q @ T.T
    oracle = ((restored - q) ** 2).sum(1) + (
        (q * ((T * T).sum(0) - 1)).sum(1) - (restored**2 - q**2).sum(1)
    ) / n[va]
    pooled = np.column_stack(
        [p[:, [j for j in range(d) if b >> j & 1]].sum(1) for b in s]
    )
    return oracle.mean(), (pdist(p, "cityblock") - pdist(pooled, "cityblock")).max() / 2


def run():
    pairs = []
    coeff = []
    features = []
    for i in IDS:
        f, c, names, p, z = load(i)
        a, order, ref, labs, meta, _, _ = prepare(i, f, c, names)
        bank = sorted({v["s"] for v in meta})
        risk = risks(a, bank)
        panels = {v["s"]: v for v in meta if v["arm"] == 1}
        candidates = (
            pd.concat([read("B_candidates", i, arm) for arm in ["B0", "R", "L"]])
            .query("mode=='adaptive'")
            .drop_duplicates(["s", "k", "alg"])
        )
        n = a.sum(1)
        prop = a / n[:, None]
        v = n > 1
        for j in range(a.shape[1]):
            variance = prop[:, j].var(ddof=1)
            noise = (prop[v, j] * (1 - prop[v, j]) / (n[v] - 1)).mean()
            features.append(
                dict(
                    file=i,
                    feature=names[order[j]],
                    mean=prop[:, j].mean(),
                    var=variance,
                    noise=noise,
                    signal=variance - noise,
                )
            )
        rows = []
        old_winners = set(legacy_rank(meta))
        for s in bank:
            ext = old.name(old.remap(s, order))
            sel = candidates[candidates.s == ext]
            r = panels[s]
            row = dict(
                file=i,
                s=ext,
                risk=risk[s][0],
                risk_SE=risk[s][1],
                pilot_C=r["c10"],
                pilot_H=r["H"],
                pilot_M=r["M"],
                pilot_loss99=r["loss"],
                B0_final=s in old_winners,
                R_final=False,
            )
            if p is not None:
                row["oracle_risk"], row["latent_loss"] = latent(a, p[:, order], s)
            if not sel.empty:
                x = sel.iloc[0]
                row.update(
                    full_Q=x.q - ref["q"],
                    full_C=x.c10 - ref["c10"],
                    full_ARI=x.ari_base,
                    delta_H=x.deltaH,
                    delta_M=x.deltaM,
                )
            rows.append(row)
        ranks = read("risk", i, "R").set_index("s").risk_finalist
        for row in rows:
            row["R_final"] = bool(ranks.loc[row["s"]])
        data = pd.DataFrame(rows)
        pairs += rows
        for y in (
            "pilot_C",
            "pilot_H",
            "pilot_M",
            "pilot_loss99",
            "full_Q",
            "full_C",
            "full_ARI",
            "delta_H",
            "delta_M",
            "oracle_risk",
            "latent_loss",
        ):
            if y in data:
                coeff.append(
                    dict(
                        file=i,
                        target=y,
                        n=data[y].notna().sum(),
                        rho=corr(data.risk, data[y]),
                    )
                )
    for name, data in [
        ("prediction", pairs),
        ("correlations", coeff),
        ("signals", features),
    ]:
        write(OUTPUT / "analysis" / f"{name}.csv", data)


if __name__ == "__main__":
    run()
