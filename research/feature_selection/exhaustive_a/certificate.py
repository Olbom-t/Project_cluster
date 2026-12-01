"""Independent obstruction basis and exact least necessary tolerance."""

from fractions import Fraction
from itertools import combinations
from numba import njit
from inputs import HERE, src, IDS, old, np, pd


@njit(cache=True)
def extremum(c, n, rows, a, b, merge, limit_num, limit_base):
    i0, j0 = rows[0], rows[1]
    num, base = 0, n[i0] * n[j0]
    for ii in range(1, len(rows)):
        i = rows[ii]
        for jj in range(ii):
            j = rows[jj]
            x = c[i, a] * n[j] - c[j, a] * n[i]
            y = c[i, b] * n[j] - c[j, b] * n[i]
            delta = abs(x) + abs(y)
            if merge:
                delta -= abs(x + y)
            denom = n[i] * n[j]
            if delta * limit_base > limit_num * denom:
                return False, i, j, delta, denom
            if delta * base > num * denom:
                i0, j0, num, base = i, j, delta, denom
    return True, i0, j0, num, base


def main():
    out = []
    for i in IDS:
        f, c, names, _, _ = src(i)
        c = np.ascontiguousarray(c, dtype=np.int64)
        n = c.sum(1)
        d = len(names)
        assert 2 * int(n.max()) ** 4 <= np.iinfo(np.int64).max
        p = c / n[:, None]
        rows = np.arange(len(c))
        panel = np.unique(np.r_[p.argmin(0), p.argmax(0), rows[:12]])
        states = []
        for a, b in combinations(range(d), 2):
            for merge in (True, False):
                args = (a, b, merge)
                _, u, v, num, base = extremum(c, n, panel, *args, 2, 1)
                states.append((Fraction(num, base), args, u, v, num, base))
        bound = Fraction(2, 1)
        file_rows = []
        for lb, (a, b, merge), u, v, num, base in sorted(states):
            exact = False
            if lb <= bound:
                exact, u, v, num, base = extremum(
                    c, n, rows, a, b, merge, bound.numerator, bound.denominator
                )
                if exact:
                    bound = min(bound, Fraction(num, base))
            mask = tuple(1 << j for j in range(d) if j not in (a, b))
            if merge:
                mask = tuple(sorted((*mask, (1 << a) | (1 << b))))
            file_rows.append(
                dict(
                    id=i,
                    s=old.name(mask),
                    action="merge" if merge else "omit_two",
                    a=a + 1,
                    b=b + 1,
                    name_a=names[a],
                    name_b=names[b],
                    source_line_i=int(f.source_line.iloc[u]),
                    source_line_j=int(f.source_line.iloc[v]),
                    numerator=num,
                    denominator=2 * base,
                    loss=num / (2 * base),
                    exact_max=exact,
                )
            )
        for r in file_rows:
            r["attains_min"] = (
                r["exact_max"]
                and Fraction(int(r["numerator"]), int(r["denominator"])) == bound / 2
            )
            assert Fraction(int(r["numerator"]), int(r["denominator"])) >= bound / 2
        out.extend(file_rows)
    pd.DataFrame(out).to_csv(HERE / "basis.csv", index=False)


if __name__ == "__main__":
    main()
