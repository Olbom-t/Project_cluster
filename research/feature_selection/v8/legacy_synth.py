import tempfile
from pathlib import Path
import numpy as np, pandas as pd
from method import ROOT, v, MODELS
from synthetic import generate
import experiment as legacy
from deliver import nested_stats


def run():
    results = []
    for sc in range(1, 9):
        for rep in range(3):
            c, y = generate(sc, rep)
            tr, te = v.panels(len(c))
            cfg = {"specs": {}}
            v.KS[:] = [k for k in v.P["k"] if k <= len(tr) // 2]

            def lock(s):
                modes, table, _ = v.search(c[tr], s, 1100000, True)
                a, k = modes["balanced"]
                num = int(table.query("algorithm==@a & k==@k").violations.iloc[0])
                cfg["specs"][s] = dict(modes=modes, training_violations=num)
                return (a, k)

            ident = lock("full")
            ss, _, _ = legacy.screen(c[tr], ident)
            for s in ss:
                lock(s)
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                h = legacy.fixed(c[te], te, cfg, out, "hold")
                b = legacy.fixed(c, np.arange(len(c)), cfg, out, "all")
                passing = []
                for s in ss:
                    good = all(
                        z[(z.spec == s) & (z["mode"] == "adaptive")].passed.item()
                        for z in (h, b)
                    )
                    if good:
                        passing.append(s)
                approved = []
                if passing:
                    for s in ["full"] + passing:
                        legacy.nested(c, tr, cfg, s, out)
                    base = nested_stats(out, "full")[0]
                    for s in passing:
                        val = nested_stats(out, s)[0]
                        if val["outer_suitable"] and all(
                            val["outer_" + m] >= base["outer_" + m] - 0.02
                            for m in MODELS
                        ):
                            r = h[(h.spec == s) & (h["mode"] == "adaptive")].iloc[0]
                            approved.append(
                                (
                                    c.shape[1] - len(v.old.removed(s)),
                                    -min(r.hyper, r.multi),
                                    s,
                                )
                            )
                choice = min(approved)[2] if approved else "full"
                for s in ss:
                    for phase, z in [("hold", h), ("whole", b)]:
                        r = z[(z.spec == s) & (z["mode"] == "adaptive")].iloc[0]
                        results.append(
                            dict(
                                sc=sc,
                                rep=rep,
                                spec=s,
                                phase=phase,
                                passed=r.passed,
                                gain=r.gain,
                                geometry=r.geometry,
                                noninferior=r.noninferior,
                                suitable=r.suitable,
                                loss99=r.loss99,
                                chosen=choice,
                            )
                        )
    pd.DataFrame(results).to_csv(ROOT / "results" / "legacy_synthetic.csv", index=False)


if __name__ == "__main__":
    run()
