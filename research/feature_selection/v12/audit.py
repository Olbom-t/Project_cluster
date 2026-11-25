from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v11"))
import method11 as old
import pandas as pd
import numpy as np


def diagnose():
    records = []
    for i in range(1, 13):
        key = f"{i:02}"
        _, c, ids = old.data(key)
        tr = old.Pipeline(c, ids)
        gr = tr.grid(tr.bits)
        win = old.choose_resolution(gr)
        for r in gr:
            prefix = [x for x in gr if x["k"] < r["k"]]
            prev = old.choose_resolution(prefix) if prefix else win
            row = dict(
                key=key,
                alg=r["alg"],
                k=r["k"],
                selected=(r is win),
                q=r["q"],
                H=r["H"],
                M=r["M"],
                sil=r["sil"],
                previous_k=prev["k"],
            )
            for m in ("H", "M", "sil"):
                row["veto_" + m] = r[m] < prev[m] - 0.02 - 1e-12
            gain = max(prev["q"] - 0.1, 0) - max(r["q"] - 0.1, 0)
            jack = np.maximum(prev["jq"] - 0.1, 0) - np.maximum(r["jq"] - 0.1, 0)
            row["gain_q"] = gain
            row["quality_gate"] = (
                gain > old.v.eps(prev["q"])
                and gain > old.quantile(7, 0.05) * np.sqrt(7) * jack.std()
            )
            row["separation_gate"] = r["sil"] > prev["sil"] + 0.02 and r["q"] <= prev[
                "q"
            ] + old.v.eps(prev["q"])
            row["largeJ_H"] = r["largeJ_H"]
            row["smallJ_H"] = r["smallJ_H"]
            records.append(row)
    pd.DataFrame(records).to_csv(HERE / "diagnosis.csv", index=False)


if __name__ == "__main__":
    diagnose()
