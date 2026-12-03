"""Re-use archived uncompressed H/M settings; measure the effect of only changing labels."""

from assignment_audit import HERE, IDS, Draw, ext, old, pd, np


def run():
    rows = []
    for i in IDS:
        native = Draw(i, "native")
        for model in ["hyper", "multi"]:
            for rep in range(2):
                dr = Draw(i, f"{model}_{rep:02d}")
                z = dr.y
                ari = old.overlap(native.y, z)[0]
                assert np.isclose(ari, dr.tab.loc[dr.tab.chosen, "base_ARI"].iloc[0])
                n, rest = ext.assignments(
                    native.F, native.F, native.y, z, native.core_margin
                )
                rows.append(
                    dict(
                        id=i,
                        model=model,
                        rep=rep,
                        alg=dr.cfg[0],
                        k=dr.cfg[1],
                        ARI=ari,
                        wrong=n,
                        rescued=len(rest),
                        rejected=n - len(rest),
                    )
                )
    pd.DataFrame(rows).to_csv(HERE / "results" / "noise.csv", index=False)


if __name__ == "__main__":
    run()
