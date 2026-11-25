"""Exchangeable direct projections on independent symmetric duplicate triples."""

from itertools import product
from experiments import *


def run():
    rows = []
    for i in range(12):
        c, y, _ = synth(3, i)
        tr = Trial(c)
        base = select_grid(tr.stage(tr.bits))
        for comparison in ("full", "one_each"):
            ref = (
                base
                if comparison == "full"
                else dict(s=(1, 4, 16), alg=base["alg"], k=base["k"])
            )
            for j in product((1, 2), (4, 8), (16, 32)):
                alt = dict(s=j, alg=base["alg"], k=base["k"])
                g = tr.full(alt)
                rows.append(
                    dict(
                        rep=i,
                        against=comparison,
                        reference=name(ref["s"]),
                        **record(alt, tr.d),
                        C10=g["c10"],
                        Q=g["q"],
                        truth=overlap(y, g["y"])[0],
                        **eq(c, ref, alt, tr),
                    )
                )
    save(rows, OUT / "equivalence", "symmetric")


if __name__ == "__main__":
    run()
