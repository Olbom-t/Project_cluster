import sys
from pathlib import Path
from diagnostics import modality
from method import ROOT, v
from synthetic import generate
import pandas as pd

rows = []
for sc in range(1, 9):
    for rep in range(3):
        c, _ = generate(sc, rep)
        d, p = modality(c)
        rows.append(dict(source="synthetic", key=sc, rep=rep, dip=d, p=p))
for key in sorted(v.P["A"] + v.P["B"]):
    _, c, _, _ = v.read_data(Path(sys.argv[1]), key)
    d, p = modality(c)
    rows.append(dict(source="historical", key=key, rep=0, dip=d, p=p))
pd.DataFrame(rows).to_csv(ROOT / "results" / "modality.csv", index=False)
