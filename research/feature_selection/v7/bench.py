"""Time one default full-profile search and one all-precinct fit with diagnostics."""

import json, sys, time, platform
from resolution import ROOT, P, old, stage_a, read_data, dist, fit, search, panels


def run(tables, key):
    out = ROOT / "results" / key
    _, c, p, _ = read_data(tables, key)
    tr, _ = panels(len(c))
    start = time.perf_counter()
    id_ = search(c[tr], "full", P["seeds"]["selection"])
    elapsed = time.perf_counter() - start
    start = time.perf_counter()
    F = dist(p)
    y, md = fit(F, id_)
    old.quality(F, y, md)
    warm_fit = time.perf_counter() - start
    import resource

    (out / "bench.json").write_text(
        json.dumps(
            dict(
                n=len(c),
                panel=len(tr),
                algorithm=id_[0],
                k=id_[1],
                search_seconds=elapsed,
                fit_and_quality_seconds=warm_fit,
                peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                platform=platform.system(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
