from run_mv import HERE, generate, np, pd
from model_mv import compare, coordinates
from ast import literal_eval
from scipy.stats import t


def main():
    rows = []
    for dest, alt, role in [("raw", False, "MV1"), ("raw_alt", True, "Rotated")]:
        for f in sorted((HERE / dest).glob("*.csv")):
            r = pd.read_csv(f).query("method==@role and mode=='auto'").iloc[0]
            sc, n, j = int(r.sc), int(r.n), int(r.rep)
            if sc not in (3, 5, 14):
                continue
            c = np.vstack(
                [
                    generate(sc, 4 * j + b, (79000 if alt else 78000) + n)[0]
                    for b in range(n // 100)
                ]
            )
            amps = coordinates(c / c.sum(1)[:, None], literal_eval(r["axes"]))
            corr = np.corrcoef(amps.T)[0, 1] if amps.shape[1] == 2 else np.nan
            dev, test = np.split(
                np.random.default_rng(820).permutation(n), [2 * n // 3]
            )
            signal = coordinates(c / c.sum(1)[:, None], ((0, 1),))
            signal_score = compare(signal, dev, test, [2], alt)[2][0].mean()
            k = int(r.nom_k)
            gains = []
            for rotated in (False, True):
                vals = compare(amps, dev, test, [k], rotated)[k][0]
                lower = vals.mean() - t.ppf(0.95, len(vals) - 1) * vals.std(
                    ddof=1
                ) / np.sqrt(len(vals))
                gains.append(vals.mean() >= 0.02 and lower > 0 and r.weight >= 0.04)
            rows.append(
                dict(
                    fixed_original=gains[0],
                    fixed_rotated=gains[1],
                    method=role,
                    sc=sc,
                    n=n,
                    rep=j,
                    axes=r["axes"],
                    corr=corr,
                    abs_corr=abs(corr),
                    test=r.test,
                    predefined_pair_score=signal_score,
                    signal_nominated=r["axes"] == "((0, 1),)",
                    support=r.support,
                )
            )
    pd.DataFrame(rows).to_csv(HERE / "mechanism.csv", index=False)


if __name__ == "__main__":
    main()
