import pandas as pd
from selection9 import ROOT, name, run, v
from pathlib import Path
import json, sys
import os

tables = Path(
    os.environ.get("V9_TABLES", "/workspace/work/feature_selection/whole_tables")
)


def save(out, key, extra=None):
    folder = ROOT / "results" / key
    folder.mkdir(parents=True, exist_ok=True)
    for k, val in out.items():
        if isinstance(val, pd.DataFrame):
            a = val.copy()
            if "s" in a:
                a["s"] = a.s.map(name)
            a.to_csv(folder / (k + ".csv"), index=False)
    if extra:
        (folder / "meta.json").write_text(
            json.dumps(extra, ensure_ascii=False), encoding="utf8"
        )


def real(key):
    f, c, p, names = v.read_data(tables, key)
    out = run(c, audit=(c.shape[1] <= 6))
    choice = (
        out["decisions"]
        .query('mode=="adaptive" and direction=="cluster" and strict==False')
        .iloc[0]
    )
    z = out["labels"][(choice.s, choice.alg, choice.k)]
    save(out, key, dict(names=names, n=len(c), base=name(out["base"][0])))
    pd.DataFrame(dict(uik=f.uik, source_line=f.source_line, group=z)).to_csv(
        ROOT / "results" / key / "labels.csv", index=False
    )
    print(key, name(choice.s), flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        real(key)
