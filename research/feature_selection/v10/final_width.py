"""Vary the actual number reaching whole-file confirmation at each dimension."""

from experiments import *


def audit(key):
    _, c, _ = data(key)
    tr = Trial(c, WIDE)
    base = select_grid(tr.stage(tr.bits))
    rows = []
    for mode in ("fixed", "adaptive"):
        pool = []
        for s in sorted(tr.candidates):
            if coords(s, tr.d) >= tr.d - 1:
                continue
            gg = tr.stage(s)
            pool.append(
                select_grid(gg)
                if mode == "adaptive"
                else next(r for r in gg if rowkey(r)[1:] == rowkey(base)[1:])
            )
        ranks = []
        for m in range(1, tr.d - 1):
            g = [r for r in pool if coords(r["s"], tr.d) == m]
            if not g:
                continue
            orders = [
                sorted(
                    g,
                    key=lambda r: (
                        tr.proxyviol(r, base),
                        -min(r["H"], r["M"]),
                        r["q"],
                        r["s"],
                    ),
                ),
                sorted(g, key=lambda r: (r["loss"], tr.proxyviol(r, base), r["s"])),
                sorted(g, key=lambda r: (-r["c10"], r["q"], r["s"])),
                sorted(g, key=lambda r: (r["q"], -min(r["H"], r["M"]), r["s"])),
            ]
            chosen = {}
            for group in zip(*orders):
                for r in group:
                    if len(chosen) < 8:
                        chosen[rowkey(r)] = r
            ranks.extend((m, j, r) for j, r in enumerate(chosen.values(), 1))
        T = max(1, 2 * tr.d * (len(ranks) + tr.d * (tr.d - 1) // 2))
        for m, j, r in ranks:
            yes, geo, gain = tr.certify(r, base, T)
            g = tr.full(r)
            rows.append(
                dict(
                    mode=mode,
                    position=j,
                    **record(r, tr.d),
                    cluster=yes,
                    geometry=geo,
                    gain=gain,
                    q=g["q"],
                    c10=g["c10"],
                    loss=g["loss"],
                )
            )
    save(rows, OUT / "final_width", key)
    print("final_width", key, flush=True)


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:]:
        audit(k)
