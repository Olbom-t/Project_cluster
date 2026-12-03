"""Check the frozen comparison independently of singleton conventions and label names."""

import numpy as np
import pandas as pd
from symmetric_rule import HERE, Space, old, ext, TOL
from near_search import Draw, IDS
from assignment_audit import groupinfo


def quality(F, z):
    _, size, q = groupinfo(F, z)
    a = ext.margins(F, z)
    return size, q, np.where(size > 1, np.maximum(-a, 0), 0)


def run():
    output = []
    for i in IDS:
        dr = Draw(i, "native")
        raw = pd.read_csv(HERE / "results" / str(i) / "native.csv")
        F = dr.F
        size0, q0, a0 = quality(F, dr.y)
        for j, r in enumerate(raw.itertuples()):
            W = old.exact_matrix(dr.c, dr.local(r.mask))
            z = old.fit(W, (r.alg, r.k))[0]
            sizes, q, a = quality(F, z)
            both = (sizes > 1) & (size0 > 1)
            assert np.sum(a - a0 > 0.02 + TOL) == r.a_bad
            assert np.sum(np.nan_to_num(q) - np.nan_to_num(q0) > 0.01 + TOL) == r.q_bad
            good = np.flatnonzero(both)
            h = good[np.argmax((q - q0)[good])]
            output.append(
                dict(
                    id=i,
                    mask=r.mask,
                    both_peer_Q=int(np.sum(both & (q - q0 > 0.01 + TOL))),
                    both_peer_A=int(np.sum(both & (a - a0 > 0.02 + TOL))),
                    largest_peer_rise=q[h] - q0[h],
                    line=dr.f.source_line.iloc[h],
                    uik=dr.f.uik.iloc[h],
                    former_Q=q0[h],
                    current_Q=q[h],
                    former_peers=size0[h] - 1,
                    current_peers=sizes[h] - 1,
                )
            )
            if j == 0:
                sp = Space(F, dr.mult)
                base = sp.describe(F, dr.y)
                cand = sp.describe(W, z)
                forward = sp.compare(cand, base)
                backwards = sp.compare(base, cand)
                np.testing.assert_array_equal(
                    cand["local"] - base["local"], -(base["local"] - cand["local"])
                )
                labels = z.max() - z
                # The frozen largest-cluster statistic uses a deterministic tie convention;
                # test invariance of all local scores and label-free flags independently.
                renamed = sp.describe(W, labels)
                np.testing.assert_allclose(renamed["local"], cand["local"], atol=1e-12)
                assert [renamed[k] for k in ("sign", "pairs", "island_loss")] == [
                    cand[k] for k in ("sign", "pairs", "island_loss")
                ]
                assert (
                    backwards["failed"] == r.reverse_failed
                    and forward["failed"] == r.failed
                )
    pd.DataFrame(output).to_csv(HERE / "results/peer_check.csv", index=False)


if __name__ == "__main__":
    run()
