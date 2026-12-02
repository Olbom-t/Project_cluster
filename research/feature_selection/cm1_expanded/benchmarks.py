from study_cm import HERE, AREA, OUT, cm, data, pd
from unittest.mock import patch
import controls as original


def main():
    loc = OUT / "bench"
    loc.mkdir(exist_ok=True, parents=True)
    records = (
        pd.read_csv(AREA / "cluster_margins/tables/Решения.csv", dtype={"mask": str})
        .query("id<100")
        .to_dict("records")
    )
    with patch.object(cm, "OUT", loc), patch.object(cm, "data", data):
        for i in [201, 202]:
            cm.run((i, None, 0))
            t = pd.read_csv(loc / str(i) / "native.csv", dtype={"mask": str})
            base = t[t.method == "full"].iloc[0]
            for m in ["CM1", "mass", "variance"]:
                opts = t[
                    t.method.str.split("+", regex=False).map(
                        lambda methods: m in methods
                    )
                    & t.accept
                ]
                r = opts.sort_values(["dim", "q"]).iloc[0] if len(opts) else base
                records.append(
                    dict(
                        id=i,
                        method=m,
                        mask=r["mask"],
                        dim=r["dim"],
                        q=r.q,
                        c10=r.c10,
                        alg=r.alg,
                        k=r.k,
                        sil=r.sil,
                        truth_ARI=r.truth_ARI,
                    )
                )
    with (
        patch.object(original, "OUT", loc),
        patch.object(original, "data", data),
        patch.object(original, "FILES", [201, 202]),
    ):
        original.main()
    pd.concat(
        [pd.DataFrame(records), pd.read_csv(loc / "controls.csv", dtype={"mask": str})],
        ignore_index=True,
    ).to_csv(OUT / "benchmarks.csv", index=False)


if __name__ == "__main__":
    main()
