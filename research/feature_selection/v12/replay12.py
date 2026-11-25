"""Equivalent early exits for feature-selection decisions in independent replays."""

from features12 import *
from numba import njit


@njit(cache=True)
def coverage_bound(F, y, k):
    sizes = np.bincount(y, minlength=k)
    counts = np.zeros(k, np.int64)
    for a in range(len(y)):
        for b in range(a):
            if y[a] == y[b] and F[a, b] <= 0.1 + 1e-12:
                counts[y[a]] += 1
    possible = 0
    for g in range(k):
        n = sizes[g] * (sizes[g] - 1) // 2
        if n and counts[g] >= 1 + int(np.floor(0.95 * (n - 1))):
            possible += sizes[g]
    return possible / len(y)


def replay(i, m, j):
    code = f"{i:02}"
    tag = f"{code}_{m}_{j:02}"
    f, c, ids = old.data(code)
    c, order = old.canonical(c, ids)
    x = old.draw(c, 8121000 + i * 1000 + j + 100000 * (m == "multi"), m)
    x, reorder = old.canonical(x, [ids[t] for t in order])
    order = [order[t] for t in reorder]
    bits = old.atom(x.shape[1])
    rows, labs = evaluate_outer(x, ("medoids", 2))
    ref = setting(rows)[0]
    nominees, meta = candidates(x, ref)
    prepared = ref, labs, nominees, meta
    if ref["c10"] >= 0.90:
        return run(i, m, j, decisions_only=True, prepared=prepared)
    F = old.exact_matrix(x, bits)
    checks = []
    for s in nominees:
        D = old.exact_matrix(x, s)
        bound = max(
            coverage_bound(F, y, ident[1]) for ident, (y, md) in old.v.fit_grid(D, GRID)
        )
        checks.append(dict(s=old.name(old.remap(s, order)), upper=bound))
        if bound >= 0.90 - 1e-12:
            return run(i, m, j, decisions_only=True, prepared=prepared)
    # At the least one order statistic must lie below the target for O10 to pass.
    # C10 <= O10 <= upper for each configuration; neither arm can deploy a nominee.
    save("B_bounds", tag, checks)
    output = []
    for mode in ("fixed", "adaptive"):
        ref_b = (
            pd.read_csv(OUT / "B_labels" / f"{code}_{mode}.csv").label.to_numpy() - 1
        )
        output.append(
            dict(
                mode=mode,
                s=old.name(bits),
                dim=len(bits) - 1,
                reduced=False,
                alg=ref["alg"],
                k=ref["k"],
                q=ref["q"],
                c10=ref["c10"],
                nominated=len(nominees),
                geo=True,
                ari_procedure=old.overlap(ref_b, labs[key(ref)])[0],
            )
        )
    save("B_choices", tag, output)
