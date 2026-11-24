from method import ROOT, v, select_features
from pathlib import Path
import pandas as pd
import sys, time

source = pd.read_csv(ROOT.parent / "v7" / "SUMMARY.csv", dtype={"id": str})
for r in source.itertuples():
    _, c, _, _ = v.read_data(Path(sys.argv[1]), r.id)
    start = time.perf_counter()
    spec, scores, checks = select_features(c, (r.algorithm, r.k))
    data = pd.DataFrame(checks).assign(
        key=r.id,
        phase=["hold", "whole"],
        chosen=spec,
        seconds=time.perf_counter() - start,
    )
    data.to_csv(ROOT / "results" / f"features_{r.id}.csv", index=False)
    print(r.id, spec, flush=True)
