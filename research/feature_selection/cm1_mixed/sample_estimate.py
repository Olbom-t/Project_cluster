"""Finite-population stratified descriptive estimate, without changing acceptance."""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent


def estimate(a, summary):
    subset = a.query("source=='random_mixed'").copy()
    sizes = summary.set_index("id")["new"]
    group = subset.groupby("id")
    m = group.size()
    assert m.eq(5).all() and set(m.index) == set(sizes.index)
    count = sum(sizes * group.rejected.mean())
    fraction = sum(sizes * group.persist_without_compression.mean()) / count
    subset["residual"] = subset.persist_without_compression - fraction * subset.rejected
    within = subset.groupby("id").residual.var(ddof=1)
    var = sizes**2 * (1 - m / sizes) * within / m / count**2
    df = var.sum() ** 2 / (var.pow(2) / (m - 1)).sum()
    delta = t.ppf(0.975, df) * np.sqrt(var.sum())
    return pd.DataFrame(
        [
            dict(
                population=int(sizes.sum()),
                sample=len(subset),
                estimate=fraction,
                low=max(0.0, fraction - delta),
                high=min(1.0, fraction + delta),
                df=df,
                unit="УИК × состав; страты — массивы",
            )
        ]
    )
