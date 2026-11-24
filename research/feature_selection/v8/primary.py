import sys
from pathlib import Path
import numpy as np, pandas as pd
from method import ROOT, v, assess
from validate import homogeneity
from diagnostics import features

rows = []
groups = []
feats = []
for key in sorted(v.P["A"] + v.P["B"]):
    s = pd.read_csv(ROOT / "results" / f"features_{key}.csv").chosen.iloc[0]
    archive = ROOT.parent / "v7" / "results" / key
    base = pd.read_csv(archive / "primary.csv")
    alg = base.algorithm.iloc[0], int(base.k.iloc[0])
    f, c, p, names = v.read_data(Path(sys.argv[1]), key)
    y, q, gg = assess(c, s, alg)
    if s == "full":
        np.testing.assert_array_equal(base.group, y)
    g = homogeneity(c, y, gg, None).assign(key=key)
    groups.append(g)
    feats.append(features(c, names, alg).assign(key=key))
    rows.append(
        pd.DataFrame(
            dict(
                key=key,
                uik=f.uik,
                source_line=f.source_line,
                group=y,
                spec=s,
                algorithm=alg[0],
                k=alg[1],
            )
        )
    )
for name, frames in [
    ("development_labels", rows),
    ("development_groups", groups),
    ("feature_info", feats),
]:
    pd.concat(frames).to_csv(ROOT / "results" / (name + ".csv"), index=False)
