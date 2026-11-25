"""Exact final-gate control at small d, including nominees discarded by screening."""

from experiments import *


def check(k, c):
    tr = Trial(c)
    b, w, _, lines = tr.run()
    assert tr.d <= 6
    P = {r["spec"] for r in lines if not r["local"]}
    tests = max(1, 2 * tr.d * (len(P) + tr.d * (tr.d - 1) // 2))
    out = []
    for s in sorted(tr.candidates):
        if coords(s, tr.d) >= tr.d - 1:
            continue
        grid = tr.stage(s)
        for mode in ("fixed", "adaptive"):
            r = (
                select_grid(grid)
                if mode == "adaptive"
                else next(r for r in grid if (r["alg"], r["k"]) == rowkey(b)[1:])
            )
            passed, gg, gain = tr.certify(r, b, tests)
            g = tr.full(r)
            out.append(
                dict(
                    mode=mode,
                    **record(r, tr.d),
                    cluster=passed,
                    geometry=gg,
                    gain=gain,
                    in_initial=name(s) in P,
                    in_checked=any(
                        z["mode"] == mode and z["spec"] == name(s) for z in lines
                    ),
                    q=g["q"],
                    c10=g["c10"],
                    loss=g["loss"],
                    original_cluster=name(w[mode, "cluster"]["s"]),
                    original_geometry=name(w[mode, "geometry"]["s"]),
                )
            )
    save(out, OUT / "exhaustive", k)
    print("complete", k, flush=True)


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:]:
        if k.startswith("S"):
            sc, i = map(int, k[1:].split("_"))
            check(k, synth(sc, i)[0])
        else:
            check(k, data(k)[1])
