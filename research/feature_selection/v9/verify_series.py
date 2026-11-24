"""Check membership of the final panel search and reproduce full-data assignments and outer ARI."""

from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from selection9 import make_plan, fit, project, stage_a, dist, overlap, MODELS, seed
from search import name, atom, ROOT, v
from pilot import tables


def keytuple(s):
    return tuple(map(int, str(s).split(".")))


def chosen(row):
    return keytuple(row.s), row.alg, int(row.k)


def verify(key):
    directory = ROOT / "results" / key
    f, c, p, _ = v.read_data(tables, key)
    full = atom(c.shape[1])
    base, _, _, curve, finals, _ = make_plan(c, audit=True)
    primary = (
        pd.read_csv(directory / "decisions.csv", dtype={"s": str})
        .query('mode=="adaptive" and direction=="cluster" and strict==False')
        .iloc[0]
    )
    s, alg, k = chosen(primary)
    y = fit(dist(project(p, s)), (alg, k))[0]
    assert np.array_equal(y, pd.read_csv(directory / "labels.csv").group)
    labels = pd.read_csv(directory / "labels.csv")
    assert labels.uik.is_unique and labels.uik.tolist() == f.uik.tolist()
    m = pd.read_csv(directory / "metrics.csv", dtype={"s": str})
    b = m[m.s == name(full)].iloc[0]
    assert (b.alg, int(b.k)) == base
    for label, df in [("curve", curve), ("finals", finals)]:
        old = pd.read_csv(directory / (label + ".csv"), dtype={"s": str})
        cols = ["s", "alg", "k", "mode", "direction"]
        new = df.copy()
        new["s"] = new.s.map(name)
        assert sorted(old[cols].itertuples(index=False, name=None)) == sorted(
            new[cols].itertuples(index=False, name=None)
        ), (key, label)
    prev = pd.read_csv(directory / "previous.csv", dtype={"s": str})
    assert chosen(prev.query('method=="9_primary"').iloc[0]) == (s, alg, k), "previous"
    assert chosen(prev.query('method=="9_full"').iloc[0]) == (full, *base), "previous"
    base_y = fit(dist(p), base)[0]
    for r in pd.read_csv(
        ROOT / "results" / "outer" / (key + ".csv"), dtype={"s": str, "original": str}
    ).itertuples():
        assert r.original == name(s), "outer"
        x = stage_a.shares(stage_a.draw(c, seed(31000000, r.model, r.rep), r.model))
        z = fit(dist(project(x, keytuple(r.s))), (r.alg, r.k))[0]
        assert np.isclose(overlap(y, z)[0], r.ari_pipeline), "outer"
        fixed = fit(dist(project(x, s)), (alg, k))[0]
        assert np.isclose(overlap(y, fixed)[0], r.ari_fixed), "outer"
    print("OK", key, flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        verify(key)
