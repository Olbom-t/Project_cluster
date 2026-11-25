from study import *
from itertools import combinations
from scipy.stats import rankdata


def ablate(rows, veto):
    def prefer(opts):
        s = max(r["sil"] for r in opts)
        return min(
            (r for r in opts if r["sil"] >= s - 0.02 - 1e-12),
            key=lambda r: (-min(r["H"], r["M"]), r["q"], r["alg"]),
        )

    curr = prefer([r for r in rows if r["k"] == 3])
    for k in old.KS[1:]:
        options = []
        for r in rows:
            if r["k"] != k or any(r[x] < curr[x] - 0.02 - 1e-12 for x in veto):
                continue
            gain = max(0, curr["q"] - 0.1) - max(0, r["q"] - 0.1)
            jack = np.maximum(0, curr["jq"] - 0.1) - np.maximum(0, r["jq"] - 0.1)
            if (
                gain > old.v.eps(curr["q"])
                and gain > old.quantile(7, 0.05) * np.sqrt(7) * jack.std()
                or r["sil"] > curr["sil"] + 0.02
                and r["q"] <= curr["q"] + old.v.eps(curr["q"])
            ):
                options.append(r)
        if options:
            curr = prefer(options)
    return curr


def main():
    rec = []
    for i in range(1, 13):
        code = f"{i:02}"
        _, c, ids = old.data(code)
        tr = old.Pipeline(c, ids)
        p = tr.grid(tr.bits)
        actual = pd.read_csv(OUT / "grid" / f"{code}.csv")
        whole = {(r.alg, r.k): r for r in actual.itertuples()}
        for alg in ("both", "medoids", "hierarchy"):
            pp = [r for r in p if alg == "both" or r["alg"] == alg]
            opts = {}
            for j in (0, 1, 2, 3):
                for veto in combinations(["H", "M", "sil"], j):
                    opts["11_veto_" + "_".join(veto)] = ablate(pp, veto)
            opts["10_same_domain"] = old.select_grid(pp)
            qr = rankdata([r["q"] for r in pp], method="min")
            sr = rankdata([-min(r["H"], r["M"]) for r in pp], method="min")
            opts["9_rank_without_cap"] = min(
                zip(pp, qr, sr),
                key=lambda z: (
                    max(z[1:]),
                    min(z[1:]),
                    z[0]["k"],
                    z[0]["q"],
                    z[0]["alg"],
                ),
            )[0]
            for tag, r in opts.items():
                w = whole[key(r)]
                rec.append(
                    dict(
                        file=code,
                        rule=tag,
                        allowed=alg,
                        alg=r["alg"],
                        k=r["k"],
                        q=w.q,
                        c10=w.c10,
                        big=w.big,
                        bigq=w.bigq,
                        panel_H=r["H"],
                        panel_M=r["M"],
                    )
                )
    save("controls", "ablations", rec)


if __name__ == "__main__":
    main()


def domain_effect():
    rows = []

    def keep(code, cohort, domain, method, r, full, truth=None, labs=None):
        z = next(v for v in full if key(v) == key(r))
        rows.append(
            dict(
                case=code,
                cohort=cohort,
                domain=domain,
                method=method,
                alg=r["alg"],
                k=r["k"],
                full_q=z["q"],
                full_c10=z["c10"],
                true_ari=old.overlap(truth, labs[key(r)])[0]
                if truth is not None
                else np.nan,
            )
        )

    for i in range(1, 13):
        code = f"{i:02}"
        _, c, ids = old.data(code)
        c, _ = old.canonical(c, ids)
        panelrows, _ = grids(c)
        full = pd.read_csv(OUT / "grid" / f"{code}.csv").to_dict("records")
        for domain, g in [("panel", panelrows), ("whole", full)]:
            locked = [r for r in g if r["k"] in old.KS]
            if domain == "panel":
                r = old.choose_resolution(locked)
            else:
                r = (
                    pd.read_csv(OUT / "decisions" / f"{code}.csv")
                    .query("mode=='11rank'")
                    .iloc[0]
                )
            for mode, z in [
                ("old_rule_old_grid", r),
                ("new_rule_old_grid", setting(locked)[0]),
                ("new_rule_new_grid", setting(g)[0]),
            ]:
                keep(code, "historical", domain, mode, z, full)
    for sc in range(1, 9):
        for i in range(9):
            c, y = sample(sc, i)
            c, _ = old.canonical(c, list(map(str, range(c.shape[1]))))
            g, l = grids(c)
            locked = [r for r in g if r["k"] in old.KS]
            for tag, r in [
                ("old_rule_old_grid", old.choose_resolution(locked)),
                ("new_rule_old_grid", setting(locked)[0]),
                ("new_rule_new_grid", setting(g)[0]),
            ]:
                keep(f"{sc}_{i}", "synthetic", "whole", tag, r, g, y, l)
    save("controls", "rule_domain", rows)
