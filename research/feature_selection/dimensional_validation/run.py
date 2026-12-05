"""Run the pinned public entry point once per reserved dataset."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from intake import HERE

sys.path.insert(0, str(HERE.parent / "dimensional_selection"))
from selection_api import fit_counts
from dimension_fit import old
from solver import exact_search, dimension, family_size
from publish_dimensions import describe


def run(i):
    start = time.monotonic()
    f = pd.read_csv(HERE / "normalized" / f"{i}.csv")
    x = f.iloc[:, 2:].to_numpy()
    names = list(f.columns[2:])
    d = len(names)
    dst = HERE / "results" / str(i)
    dst.mkdir(exist_ok=True, parents=True)
    t = exact_search(x)
    feasible = [s for s, v in t.items() if v[0] and 0 < dimension(s, d) < d - 1]
    geoms = [s for s in feasible if old.reconstruct(x, s) <= 0.02 + 1e-14]
    ga = dict(family=family_size(d), visited=len(t), tv=len(feasible), both=len(geoms))
    (dst / "ga1.json").write_text(json.dumps(ga))
    print(i, "GA1", ga, "start fit", flush=True)
    result = fit_counts(x, names, seed_id=i)
    for k, data in result.items():
        if isinstance(data, pd.DataFrame):
            data = data.copy()
            if "mask" in data and k not in ("comparisons", "replays"):
                keys = data["mask"].unique()
                meta = pd.DataFrame([dict(mask=m, **describe(m, names)) for m in keys])
                data = data.merge(meta, on="mask", validate="many_to_one")
            data.to_csv(dst / (k + ".csv"), index=False)
    assign = f[["source_line", "uik"]].copy()
    assign["practical"] = result["labels"]
    assign["strict"] = result["production_labels"]
    assert (
        len(assign) == len(x)
        and assign.notna().all().all()
        and (assign.iloc[:, 2:] > 0).all().all()
    )
    assign.to_csv(dst / "labels.csv", index=False)
    out = dict(
        id=i,
        n=len(x),
        d=d,
        recommendation=result["recommendation"],
        production=result["production"],
        elapsed_seconds=round(time.monotonic() - start, 2),
    )
    (dst / "outcome.json").write_text(json.dumps(out))
    print(out, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, [int(a) for a in sys.argv[1:]] or (23, 21, 24, 22)))
