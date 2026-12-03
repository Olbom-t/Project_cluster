"""Measure the actual adaptive configuration for a reproducible sample of the prior open masks."""

from sweep import HERE, AREA, IDS, Draw, read, np
import pandas as pd
import sqlite3
import json


def run(i):
    folder = HERE / "results" / str(i)
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "sample.csv"
    prev = read(file).to_dict("records") if file.exists() else []
    done = {r["mask"] for r in prev}
    archive = read(AREA / "cm1_near/results" / str(i) / "native/final.csv")
    cases = sorted(archive.loc[archive.status.eq("open") & archive.dim.eq(12), "mask"])
    masks = np.random.default_rng(438500 + i).choice(cases, size=5, replace=False)
    dr = Draw(i, "native")
    for s in masks:
        if s in done:
            continue
        row = None
        if (folder / "native.sqlite").exists():
            with sqlite3.connect(folder / "native.sqlite") as db:
                hit = db.execute(
                    "select evidence from verdict where mode='adaptive' and mask=?",
                    (s,),
                ).fetchone()
            if hit:
                row = json.loads(hit[0])
        if row is None:
            dr.assess(s)
            row = dr.rows[s]
        prev.append(dict(row, id=i, source="random_mixed", family="mixed"))
        pd.DataFrame(prev).to_csv(file, index=False)


if __name__ == "__main__":
    for i in IDS:
        run(i)
