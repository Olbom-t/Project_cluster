"""Upper certificates by degree supply and constructive diameter packings."""

from run_tv import HERE, DEV, src, old, pd, np, write, GRID, LEVELS, group, crit
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def dual_bounds(deg):
    n = len(deg)
    # Upward rounding of degrees and size ranges only relaxes feasibility.
    edges = np.unique(
        np.r_[np.arange(0, 21), np.ceil(np.geomspace(21, n, 35)).astype(int), n]
    )
    caps = edges[np.searchsorted(edges, deg)]
    u, supply = np.unique(caps, return_counts=True)
    sizes = np.unique(np.r_[12, np.ceil(np.geomspace(12, n, 48)).astype(int), n + 1])
    lo, hi = sizes[:-1], sizes[1:] - 1
    bands = len(lo)
    b = len(u)
    A = np.zeros((b + bands + 1, bands * b))
    for j, (a, z) in enumerate(zip(lo, hi)):
        ix = j * b + np.arange(b)
        A[np.arange(b), ix] = 1
        m = np.arange(a, z + 1)
        pairs = m * (m - 1) // 2
        far = pairs - (95 * (pairs - 1) // 100 + 1)
        A[b + j, ix] = np.maximum(0, a - 1 - u) - max(2 * far / m)
        A[-1, ix] = 1 / z
    M = csr_matrix(A)
    out = {}
    for k in GRID:
        rhs = np.r_[supply, np.zeros(bands), k]
        fit = linprog(
            -np.ones(len(u) * bands), A_ub=M, b_ub=rhs, bounds=(0, None), method="highs"
        )
        assert fit.success
        # Turn floating-point dual into a feasible upper certificate.
        y = np.maximum(0, -fit.ineqlin.marginals)
        deficit = np.maximum(0, 1 - M.T @ y).reshape(bands, b).max(0)
        y[:b] += deficit + 1e-9
        assert np.min(M.T @ y) >= 1 - 1e-12
        out[k] = min(n, int(np.floor(rhs @ y + 1e-6))) / n
    return out


def pack(D, tau):
    n = len(D)
    fold = np.random.default_rng(97831).permutation(n) % 8
    g = D <= tau / 2
    free = np.ones(n, bool)
    count = g.sum(1)
    items = []
    rows = []
    for k in range(1, 81):
        if k in GRID:
            rest = np.flatnonzero(free)
            vals, q, se = group(D, rest, fold)
            groups = items + [(len(rest), q, se)]
            rows.append(
                dict(
                    k=k,
                    used=len(groups),
                    ball=sum(
                        s
                        for s, q, se in groups
                        if q + crit(len(groups)) * se <= tau + 1e-12
                    )
                    / n,
                    min_size=min(v[0] for v in groups),
                )
            )
        lead = np.argmax(np.where(free, count, -1))
        ids = np.flatnonzero(g[lead] & free)
        if len(ids) < 12 or free.sum() - len(ids) < 12:
            continue
        _, q, se = group(D, ids, fold)
        items.append((len(ids), q, se))
        free[ids] = False
        count -= g[:, ids].sum(1)
    return rows


if __name__ == "__main__":
    for i in DEV:
        path = HERE / "out" / f"{i:02}" / "reach.csv"
        if path.exists():
            continue
        _, c, _, _, _ = src(i)
        D = old.exact_matrix(c, old.atom(c.shape[1]))
        rows = []
        for tau in LEVELS:
            b = dual_bounds((D <= tau + 1e-12).sum(1) - 1)
            for r in pack(D, tau):
                rows.append(
                    dict(file=i, level=round(100 * tau), lp_upper=b[r["k"]], **r)
                )
        write(path, rows)
