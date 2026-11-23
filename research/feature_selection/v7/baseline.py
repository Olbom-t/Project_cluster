"""Historical or transported full-profile baseline under the unmodified v5 rule."""

import sys, json
import pandas as pd
from resolution import ROOT, P, old, read_data


def run(tables, key):
    out = ROOT / "results" / key
    out.mkdir(exist_ok=True, parents=True)
    if key in P["A"]:
        cfg = json.loads((old.ROOT / "results" / key / "locked.json").read_text())
        algorithm, k, comp = cfg["algorithm"], cfg["k"], cfg["compromise"]
        method = "historical"
    else:
        _, c, _, _ = read_data(tables, key)
        tr, _ = old.split(len(c))
        target = out / "v5_grid"
        target.mkdir(exist_ok=True)
        algorithm, k, comp = old.grid(c[tr], target)
        method = "transported_full_profile"
    (out / "v5.json").write_text(
        json.dumps(
            dict(algorithm=algorithm, k=k, compromise=bool(comp), origin=method),
            indent=2,
        )
    )
    print(key, algorithm, k, flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:]:
        run(sys.argv[1], key)
