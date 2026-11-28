"""Paired timing, same bank and budgets. Excludes common search and final fitting."""

from common_fs import *
from runpy import run_path

# The historical v10 engine already owns the import name experiments.
prepare = run_path(str(ROOT / "experiments.py"))["prepare"]


def benchmark():
    rows = []
    for i in [1, 2, 19, 20]:
        f, c, names, _, _ = load(i)
        a, order, ref, labels, meta, _, _ = prepare(i, f, c, names)
        bank = sorted({r["s"] for r in meta})
        b = len(legacy_rank(meta))
        for j in range(3):
            for arm in ("B0", "R") if j % 2 == 0 else ("R", "B0"):
                start = time.perf_counter()
                if arm == "B0":
                    ids = legacy_rank(pilot_rows(a, ref, bank))
                    assert ids == legacy_rank(meta)
                else:
                    score = risks(a, bank)
                    ids = sorted(bank, key=lambda s: (score[s][0], s))[:b]
                rows.append(
                    dict(
                        file=i,
                        rep=j,
                        arm=arm,
                        seconds=time.perf_counter() - start,
                        bank=len(bank),
                        nom=len(ids),
                    )
                )
    write(OUTPUT / "analysis" / "benchmark.csv", rows)


if __name__ == "__main__":
    benchmark()
