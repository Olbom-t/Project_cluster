"""Export only ID-specific archives and unchanged project routines."""

from pathlib import Path
import sys, inspect, shutil
import numpy as np, pandas as pd

P = Path(__file__).resolve().parent
A = P.parent
sys.path[:0] = [
    str(A / "integrated_selection/sufficiency"),
    str(A / "dimensional_selection"),
]
import suff
import dimension_fit as df
import recommend as rec


def export(i):
    path = P / str(i)
    path.mkdir(exist_ok=True)
    keys, x, names, *_ = df.load(i)
    pd.concat([keys, pd.DataFrame(x, columns=names)], axis=1).to_csv(
        path / "input.csv", index=False
    )
    root = A / "dimensional_selection"

    def read(name):
        return pd.read_csv(root / "tables" / f"{name}.csv").query(f"id=={i}")

    sel = read("assignments").practical_mask.iloc[0]
    masks = pd.read_csv(root / f"results/{i}/native.csv")
    anchor = pd.read_csv(
        A / "integrated_selection/sufficiency/results/native.csv"
    ).query("id==@i and anchor")
    masks["practical"] = masks["mask"] == sel
    assert masks.practical.sum() == 1
    masks = pd.concat(
        [
            masks,
            pd.DataFrame(
                {"mask": anchor["mask"], "methods": "anchor", "practical": False}
            ),
        ]
    )
    masks[
        ["mask", "methods", "practical", "alg", "k", "q", "worst", "sil", "c10"]
    ].to_csv(path / "archive.csv", index=False)
    with np.load(root / f"results/{i}/labels.npz") as arc:
        np.testing.assert_array_equal(keys.source_line, arc["source_line"])
        np.savez_compressed(
            path / "labels.npz", **{s: arc[s] for s in arc.files if s != "source_line"}
        )
    read("holdout").to_csv(path / "holdout.csv", index=False)
    full = A / ("robust_code/7" if i == 7 else f"boundary_shift/{i}")
    if i == 7:
        lab = pd.read_csv(full / "assignments.csv").query("arm=='core'")
        np.testing.assert_array_equal(keys.source_line, lab.source_line)
        np.save(path / "tree.npy", lab.group.to_numpy() - 1)


if __name__ == "__main__":
    shutil.copyfile(A / "robust_code/noise_tree.py", P / "noise_tree.py")
    shutil.copyfile(A / "thesis_final/frozen.py", P / "frozen.py")
    (P / "routines.py").write_text(
        '''"""Original a18 rankings, CM margins and Cluster_sufficiency local damage."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from numba import njit
CRITERIA = '''
        + repr(df.CRITERIA)
        + "\n"
        + "\n".join(
            inspect.getsource(f)
            for f in (rec.rank_points, rec.select, df.margins, suff.local, df.budgets)
        )
    )
    export(int(sys.argv[1]))
