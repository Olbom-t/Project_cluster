"""Matched diagnostics on the first four primary n=100 files per condition."""

from run_mv import (
    HERE,
    old,
    np,
    pd,
    generate,
    evaluate,
    setting,
    key,
    ari,
    worst,
    write,
)
from criterion import decide
from generation_ol import feat
from automatic import evaluate_set
from tempfile import TemporaryDirectory
from pathlib import Path


def run():
    records = []
    for sc in (0, 3, 5, 10, 11, 13, 14):
        for j in range(4):
            x, _, z, _ = generate(sc, 4 * j, 78100)
            names = [str(i) for i in range(4)]
            c, order = old.canonical(x, names)
            atom = old.atom(4)
            base, labs = evaluate(c)
            ref = setting(base)[0]
            pipe = old.Pipeline(x, names)
            a = pipe.external(pipe.run(assignments_only=True)["A"][0])
            ss, _ = feat.candidates(c, ref)
            f = pd.DataFrame(
                dict(source_line=np.arange(100) + 2, uik=np.arange(100) + 1)
            )
            with TemporaryDirectory() as temp:
                opts, _ = evaluate_set(
                    sc * 100 + j, f, x, names, c, order, ref, labs, ss, Path(temp)
                )
            ms = old.spec(next(v["s"] for v in opts if v["mode"] == "adaptive"))
            td = decide(x)[0]
            for method, s in [("12D_B", ms), ("TD1", td), ("A", a)]:
                grid, Y = (
                    (base, labs) if s == atom else evaluate(c, old.backmap(s, order))
                )
                r = setting(grid)[0]
                y = Y[key(r)]
                records.append(
                    dict(
                        sc=sc,
                        n=100,
                        rep=j,
                        method=method,
                        reduced=s != atom,
                        mask=old.name(s),
                        k=r["k"],
                        ARI=ari(z, y) if z is not None else np.nan,
                        J=worst(z, y) if z is not None else np.nan,
                        q=r["q"],
                        c10=r["c10"],
                    )
                )
    write(HERE / "previous.csv", records)


if __name__ == "__main__":
    run()
