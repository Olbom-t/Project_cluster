import pandas as pd

"""Oracle checks explain failures and have no influence on the selector."""
from synthetic import generate
from method import ROOT, assess, compare, candidates, selection, v, old
from sklearn.metrics import adjusted_rand_score

rows = []
for sc in [2, 3, 4, 6, 7, 8]:
    for r in range(3):
        c, y = generate(sc, r)
        ident = selection(c)
        tr, te = v.panels(len(c))
        d = c.shape[1]
        s = old.maskid("pool", [d - 2, d - 1])
        candidate = candidates(c[tr]).iloc[0].spec
        b, _, _ = assess(c, "full", ident)
        for spec in [s, old.maskid("drop", [d - 2, d - 1])]:
            z, _, _ = assess(c, spec, ident)
            checks = compare(c, spec, ident)
            rows.append(
                dict(
                    sc=sc,
                    rep=r,
                    candidate=candidate,
                    operation=spec,
                    base_ARI=adjusted_rand_score(y, b),
                    oracle_ARI=adjusted_rand_score(y, z),
                    **checks,
                )
            )
pd.DataFrame(rows).to_csv(ROOT / "results" / "oracle.csv", index=False)
