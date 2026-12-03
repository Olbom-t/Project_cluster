"""Full, paired CM1.2-D replay for a native nominee, including both search queues."""

import sys
import numpy as np
import pandas as pd
from complete import close
from near_search import HERE, IDS, Draw, evaluate, read, old
from outcomes import chance
import outcomes
from publish_decisions import external_verdict


def replay(i):
    folder = HERE / "results" / str(i)
    native = read(folder / "native/verdict.csv").iloc[0]
    if not native.reduced:
        return
    original = Draw(i, "native")
    native_row = (
        read(folder / "native/final.csv").set_index("mask").loc[native.selected]
    )

    def labels(draw, mask, row):
        if mask == draw.base["mask"]:
            return draw.y
        return old.fit(
            old.exact_matrix(draw.c, draw.local(mask)), (row.alg, int(row.k))
        )[0]

    y0 = labels(original, native.selected, native_row)
    out = []
    # Draw can reconstruct missing historical baselines; keep that cache with this study.
    outcomes.OUT = HERE / "results" / "history_cache"
    for model in ["hyper", "multi"]:
        for j in range(16):
            tag = f"{model}_{j:02}"
            path = folder / tag
            dr = Draw(i, tag)
            if not (path / "search.csv").exists():
                evaluate(dr, path)
            if not (path / "verdict.csv").exists():
                # Do not let transient caches from the first search change the second queue.
                dr = Draw(i, tag)
                close(dr, path)
            choice = read(path / "verdict.csv").iloc[0]
            rr = (
                read(path / "final.csv").set_index("mask").loc[choice.selected]
                if choice.reduced
                else dr.base.copy()
            )
            z = labels(dr, choice.selected, rr)
            ari, peer, _ = chance(y0, z, 91000 + j)
            ab, pb, _ = chance(original.y, dr.y, 91000 + j)
            row = dict(
                model=model,
                rep=j,
                reduced=choice.reduced,
                mask=choice.selected,
                ARI=ari,
                delta_ARI=ari - ab,
                delta_J=peer.mean() - pb.mean(),
                gain_Q=dr.base.q - rr.q,
                gain_C=rr.c10 - dr.base.c10,
            )
            for k in ("q", "c10", "sil", "bigq", "worst"):
                v = dr.base.get(k, np.nan)
                if pd.isna(v):
                    v = dr.geometry[1][k]
                w = rr[k] if choice.reduced else v
                row["slack_" + k] = (
                    w - v + 0.02 if k in ("c10", "sil") else old.v.eps(v) - (w - v)
                )
            out.append(row)
    draws = pd.DataFrame(out)
    draws.to_csv(folder / "confirmation.csv", index=False)
    candidate = native_row.copy()
    candidate["reduced"] = True
    (folder / "external.txt").write_text(external_verdict(candidate, draws) + "\n")


if __name__ == "__main__":
    for i in list(map(int, sys.argv[1:])) or IDS:
        replay(i)
