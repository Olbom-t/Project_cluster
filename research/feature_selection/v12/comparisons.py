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
