from pathlib import Path
import sys, pandas as pd
from validate import choose_features
from method import v, ROOT, seed, stage_a, MODELS, selection, fit, dist, overlap


def run(tables, key):
    _, c, _, _ = v.read_data(tables, key)
    alg = selection(c)
    s, _, _, _ = choose_features(c, alg)

    def labels(x, sp, ident):
        return fit(dist(stage_a.shares(x), sp), ident)[0]

    y = labels(c, s, alg)
    rows = []
    for h, m in enumerate(MODELS):
        for r in range(4):
            x = stage_a.draw(c, seed(17000000, m, r), m)
            b = 21000000 + h * 2000000 + r * 40000
            new = selection(x, base=b)
            sp, cand, _, _ = choose_features(x, new, base=b + 12000)
            z = labels(x, sp, new)
            ari = overlap(y, z)[0]
            fixed = overlap(y, labels(x, s, alg))[0] if (s, alg) != (sp, new) else ari
            rows.append(
                dict(
                    key=key,
                    model=m,
                    rep=r,
                    original_spec=s,
                    original_algorithm=alg[0],
                    original_k=alg[1],
                    candidate=cand,
                    spec=sp,
                    algorithm=new[0],
                    k=new[1],
                    ari=ari,
                    fixed=fixed,
                )
            )
    pd.DataFrame(rows).to_csv(
        ROOT / "results" / f"feature_outer_{key}.csv", index=False
    )
    print(key, flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:]:
        run(Path(sys.argv[1]), key)
