"""Controlled candidate-pool comparisons using a common reference evaluation."""

from experiments import *

STRATEGIES = {
    "legacy_budget": dict(panel=144, pairs=192, beam=4, finalists=2),
    "panel144": dict(panel=144),
    "panel384": dict(panel=384),
    "pairs192": dict(pairs=192),
    "pairs768": dict(pairs=768),
    "pairs6144": dict(pairs=6144),
    "beam3": dict(beam=3),
    "beam12": dict(beam=12),
    "finalists2": dict(finalists=2),
    "finalists8": dict(finalists=8),
    "primary": {},
    "wide": WIDE,
}


def audit(key, c, synthetic=False):
    start = perf_counter()
    tr = Trial(c, WIDE)
    bags = {}
    screening = []
    options = (
        STRATEGIES
        if not synthetic
        else {k: STRATEGIES[k] for k in ("legacy_budget", "primary", "wide")}
    )
    for strategy, changes in options.items():
        settings = SETTINGS | changes
        if strategy == "wide":
            shortlisted = tr.short
            total = tr.broad
        else:
            _, shortlisted, total = search(
                c,
                panel_size=settings["panel"],
                pairs=settings["pairs"],
                beam=settings["beam"],
                finalists=settings["finalists"],
            )
        bags[strategy] = shortlisted | historical(tr.d) | {tr.bits}
        screening.append(
            dict(
                strategy=strategy,
                **settings,
                broad=total,
                short=len(shortlisted),
                with_history=len(bags[strategy]),
            )
        )
    tight = {s for pool in bags.values() for s in pool}
    universe = tr.candidates | tight
    # Compare all candidate banks against one common, widest evaluated union.
    base = select_grid(tr.stage(tr.bits))
    rows = []
    for mode in ("fixed", "adaptive"):
        g = {}
        for s in sorted(universe):
            a = tr.stage(s)
            g[s] = (
                select_grid(a)
                if mode == "adaptive"
                else next(
                    r for r in a if (r["alg"], r["k"]) == (base["alg"], base["k"])
                )
            )
        for dr in ("cluster", "geometry"):

            def score(r):
                return (
                    tr.proxyviol(r, base) + int(dr == "geometry" and r["loss"] > 0.02),
                    -min(r["H"], r["M"]),
                    r["q"],
                    -r["c10"],
                    r["loss"],
                    r["s"],
                )

            for dim in range(1, tr.d - 1):
                candidates = [r for s, r in g.items() if coords(s, tr.d) == dim]
                ref = min(candidates, key=score)
                for tag, bag in bags.items():
                    best = min((r for r in candidates if r["s"] in bag), key=score)
                    practical = (
                        score(best)[0] > score(ref)[0]
                        or min(ref["H"], ref["M"]) - min(best["H"], best["M"]) > 0.02
                        or best["q"] - ref["q"] > 0.01
                        or ref["c10"] - best["c10"] > 0.02
                    )
                    rows.append(
                        dict(
                            mode=mode,
                            direction=dr,
                            dim=dim,
                            strategy=tag,
                            reference=name(ref["s"]),
                            found=name(best["s"]),
                            exact_miss=ref["s"] not in bag,
                            practical_miss=practical,
                            reference_states=len(candidates),
                            deltaQ=best["q"] - ref["q"],
                            deltaC=best["c10"] - ref["c10"],
                            deltaS=min(best["H"], best["M"]) - min(ref["H"], ref["M"]),
                            exhaustive=tr.d <= 6,
                        )
                    )
    folder = OUT / "sensitivity" / key
    save(rows, folder, "comparisons")
    save(screening, folder, "settings")
    if not synthetic:
        original = tr.candidates
        tr.candidates = universe
        b, w, _, lines = tr.run()
        save(
            [
                dict(
                    mode=m,
                    direction=d,
                    **record(r, tr.d),
                    q=tr.full(r)["q"],
                    c10=tr.full(r)["c10"],
                    seconds=perf_counter() - start,
                )
                for (m, d), r in w.items()
            ],
            folder,
            "wide_decisions",
        )
        save(lines, folder, "wide_gates")
        tr.candidates = original
    print("audit", key, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:]:
        if k.startswith("S"):
            sc, i = map(int, k[1:].split("_"))
            audit(k, synth(sc, i)[0], True)
        else:
            audit(k, data(k)[1])
