"""Independent checks of archived audit counts, known controls and exports."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from openpyxl import load_workbook

root = Path(__file__).resolve().parent
r = root / "results"
labels = pd.read_csv(r / "development_labels.csv")
assert len(labels) == 29743 and not labels.duplicated(["key", "uik"]).any()
assert labels.groupby("key").group.nunique().equals(labels.groupby("key").k.first())
pairs = pd.read_csv(r / "calibration_pairs.csv")
for _, g in pairs.groupby(["key", "target"]):
    p = np.array([json.loads(x) for x in g.shares])
    n = np.array([json.loads(x) for x in g.votes])
    np.testing.assert_allclose(n / n.sum(1)[:, None], p)
    np.testing.assert_allclose(abs(p[0] - p[1]).sum() / 2, g.actual.iloc[0])
audit = pd.read_csv(r / "audited_reductions.csv")
assert len(audit) == 48 and len(pd.read_csv(r / "feature_info.csv")) == 108


def frames(p):
    return pd.concat([pd.read_csv(f) for f in sorted(r.glob(p))])


s = frames("synth_[1-8]*.csv")
assert len(s) == 24 * 8
mini = s[s.method == "minimal"]
assert mini[mini.sc == 2].spec.eq("pool_3.4").all() and mini[mini.sc != 2].full.all()
assert len(frames("synthouter_*.csv")) == 144
a = frames("feature_outer_*.csv")
assert len(a) == 96 and a.key.nunique() == 12
payload = pd.read_csv(r / "replay11" / "01" / "outer.csv")
assert payload.groupby("model").size().eq(16).all()
assert list(payload[payload.spec != "full"].groupby("model").size()) == [2, 3]
with (root / "AUDIT.xlsx").open("rb") as f:
    w = load_workbook(f, read_only=True)
    assert w["Разметка 29743 УИК"].max_row == 29744
    assert w["Синтетика"].max_row == 193
    w.close()
print(
    "12 массивов; 29 743 уникальные метки; 108 признаков; 24 генерации; 48 исторических сравнений; Excel и примеры пар проверены."
)
