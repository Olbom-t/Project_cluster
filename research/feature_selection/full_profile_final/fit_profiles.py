"""Fit the production control on all rows, with optional experimental labels."""

from pathlib import Path
import sys
import numpy as np
from median_partition import partition, anchored_partition

AREA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AREA / "cm1_sufficient"))
from outcomes import old, margins
from structure12 import evaluate, setting, key


def fit_counts(counts, names=None, *, diagnostics=False):
    """Integer vote counts in ballot order. Output labels numbered from one."""
    raw = np.asarray(counts)
    if (
        raw.ndim != 2
        or not np.issubdtype(raw.dtype, np.integer)
        or (raw < 0).any()
        or (raw.sum(1) <= 0).any()
    ):
        raise ValueError(
            "Expected complete, nonnegative integer vote counts with positive totals"
        )
    c, order = old.canonical(raw, names)
    rows, labels = evaluate(c)
    chosen, _ = setting(rows)
    alg, k = key(chosen)
    base = labels[(alg, k)]
    result = dict(algorithm=alg, k=k, labels=base + 1)
    if diagnostics:
        shares = raw / raw.sum(1, keepdims=True)
        F = old.exact_matrix(c, old.atom(raw.shape[1]))
        free, _, free_ok = partition(shares, k)
        anchored, _, anchored_ok = anchored_partition(shares, F, base, margins(F, base))
        result.update(
            free_labels=free + 1,
            anchored_labels=anchored + 1,
            free_converged=free_ok,
            anchored_converged=anchored_ok,
        )
    return result
