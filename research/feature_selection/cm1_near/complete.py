"""Close the elementary near-full families; audit the pair gate on the whole layer."""

from near_search import (
    HERE,
    AREA,
    IDS,
    D,
    GRID,
    Draw,
    read,
    old,
    np,
    pd,
    njit,
    near,
    compose,
    name,
    impossible,
    confirm,
)
import sys
import time


@njit(cache=True)
def exact_pairs(x, n, y, F, core):
    """Integer contraction identities for all three types of operation at once."""
    # Last index 0 denotes merge, 1..14 denotes an omitted position, 15 double omission.
    out = np.full((D, D, D + 2, 2), -1, np.int32)
    for pos, u in enumerate(core):
        for v in core[:pos]:
            if y[u] == y[v] or F[u, v] <= 0.1 + 1e-12:
                continue
            z = x[u] * n[v] - x[v] * n[u]
            az = np.abs(z)
            required = az.sum() - (n[u] * n[v]) // 25
            maximum = az.max()
            if 3 * maximum < required:
                continue
            for a in range(D):
                for b in range(a + 1, D):
                    if az[a] + az[b] >= required and out[a, b, D + 1, 0] < 0:
                        out[a, b, D + 1, 0] = u
                        out[a, b, D + 1, 1] = v
                    loss = az[a] + az[b] - abs(z[a] + z[b])
                    if loss + maximum < required:
                        continue
                    if loss >= required and out[a, b, 0, 0] < 0:
                        out[a, b, 0, 0] = u
                        out[a, b, 0, 1] = v
                    for c in range(D):
                        if (
                            c != a
                            and c != b
                            and loss + az[c] >= required
                            and out[a, b, c + 1, 0] < 0
                        ):
                            out[a, b, c + 1, 0] = u
                            out[a, b, c + 1, 1] = v
    return out


@njit(cache=True)
def reduced_matrix(F, x, n, a, b, merge):
    N = len(n)
    out = np.zeros_like(F)
    for i in range(1, N):
        for j in range(i):
            den = 2 * n[i] * n[j]
            num = int(np.rint(F[i, j] * den))
            za = x[i, a] * n[j] - x[j, a] * n[i]
            zb = x[i, b] * n[j] - x[j, b] * n[i]
            num -= abs(za) + abs(zb)
            if merge:
                num += abs(za + zb)
            out[i, j] = num / den
            out[j, i] = out[i, j]
    return out


@njit(cache=True)
def group_refusal(F, z, big_limit, worst_limit):
    sizes = np.bincount(z)
    largest = np.argmax(sizes)
    for index in range(len(sizes) + 1):
        g = largest if index == 0 else index - 1
        if index > 0 and g == largest:
            continue
        members = np.flatnonzero(z == g)
        number = len(members) * (len(members) - 1) // 2
        if not number:
            continue
        cutoff = min(big_limit, worst_limit) if g == largest else worst_limit
        # The lower of the two order statistics used in the interpolated Q95 exceeds the limit.
        required = number - int(0.95 * (number - 1))
        count = 0
        for a in range(len(members)):
            for b in range(a):
                count += F[members[a], members[b]] > cutoff
            if count >= required:
                return (
                    g,
                    count,
                    number,
                    cutoff,
                    3 if g == largest and big_limit <= worst_limit else 4,
                )
    return -1, 0, 0, 0.0, 0


def extra_refusal(dr, W, z, limits):
    g, count, total, limit, reason = group_refusal(dr.F, z, *limits)
    if g >= 0:
        return dict(
            group=g, pairs_above=count, pairs_total=total, limit=limit, reason=reason
        )
    from near_search import ext

    a, b = ext.margins(dr.F, z), ext.margins(W, z)
    wrong = (
        ((dr.core_margin > 0.02 + 1e-12) & ((a <= 1e-12) | (b <= 1e-12)))
        | ((a > 0.02 + 1e-12) & (b <= 1e-12))
        | ((b > 0.02 + 1e-12) & (a <= 1e-12))
    )
    if wrong.any():
        n, rescued = ext.assignments(dr.F, W, dr.y, z, dr.core_margin)
        rejected = np.setdiff1d(np.flatnonzero(wrong), rescued)
        if n > len(rescued):
            i = rejected[0]
            return dict(line=dr.f.source_line.iloc[i], margin=a[i], reason=5)
    return None


def close(dr, path):
    start = time.monotonic()
    t = read(path / "search.csv")
    rows = {r["mask"]: r for r in t.to_dict("records")}
    proof = []
    h = (
        read(AREA / "cm1_search/results/native_fits.csv").query("id==@dr.i")
        if dr.tag == "native"
        else pd.DataFrame(columns=["mask"])
    )
    for r in h.to_dict("records"):
        s = r["mask"]
        if s in rows and rows[s]["status"] == "open":
            rows[s].update(
                status="historical",
                **{
                    k: r[k] for k in ["failures", "alg", "k", "q", "old_bad", "rescued"]
                },
            )
    x = np.ascontiguousarray(dr.c[:, np.argsort(dr.order)])
    n = x.sum(1)
    assert 4 * int(n.max()) ** 2 < 2**52
    core = np.flatnonzero(dr.core_margin > 0.02 + 1e-12)
    full = exact_pairs(x, n, dr.y, dr.F, core)
    core = core[np.argsort(-dr.core_margin[core], kind="stable")]
    checked = set()
    limits = [
        dr.geometry[1][k] + old.v.eps(dr.geometry[1][k]) + 1e-12
        for k in ("bigq", "worst")
    ]
    measured = (
        read(HERE / "measured.csv").query("id==@dr.i").set_index("mask")
        if dr.tag == "native"
        else pd.DataFrame()
    )
    for family, merges, omit in near():
        mask = name(compose(merges, omit))
        row = rows[mask]
        a, b = [j for j in range(D) if ((merges[0] if merges else omit) >> j) & 1]
        op = (omit.bit_length() if omit else 0) if merges else D + 1
        u, v = full[a, b, op]
        if u >= 0:
            assert row["status"] in ("open", "pair", "pair_full", "adaptive")
            if row["status"] == "adaptive":
                assert row["failures"] == "protected_pair"
            if row["status"] == "open":
                row.update(
                    status="pair_full",
                    line_i=dr.f.source_line.iloc[u],
                    line_j=dr.f.source_line.iloc[v],
                )
            row["pair_gate"] = "fail"
            continue
        assert row["status"] not in ("pair", "pair_full")
        row["pair_gate"] = "pass"
        if family == "mixed" or row["status"] != "open":
            continue
        if mask in measured.index:
            row.update(measured.loc[mask].drop(labels=["id"]).dropna().to_dict())
            continue
        W = reduced_matrix(dr.F, x, n, a, b, family == "merge")
        if family not in checked:
            assert np.array_equal(W, old.exact_matrix(dr.c, dr.local(mask)))
            checked.add(family)
        cert = []
        for (alg, k), (z, _) in old.v.fit_grid(W, GRID):
            u, margin, why = impossible(dr.F, dr.y, z, core)
            info = (
                extra_refusal(dr, W, z, limits)
                if u < 0
                else dict(line=dr.f.source_line.iloc[u], margin=margin, reason=why)
            )
            if info is None:
                break
            cert.append(dict(mask=mask, alg=alg, k=k, **info))
        del W
        if len(cert) == 2 * len(GRID):
            proof.extend(cert)
            row.update(
                status="all_settings",
                failures="individual"
                if all(w["reason"] in (0, 1, 2, 5) for w in cert)
                else "setting_specific",
            )
        else:
            dr.assess(mask)
            row.update(status="adaptive")
    configs = {
        dr.local(s): ((dr.rows[s]["alg"], int(dr.rows[s]["k"])), dr.reduced_labels(s))
        for s in dr.pending
    }
    if configs:
        for s, r in confirm(dr.c, dr.cfg, dr.y, configs, dr.mult).items():
            dr.rows[old.name(old.remap(s, dr.order))].update(r)
    for s, r in dr.rows.items():
        rows[s].update(r)
    out = pd.DataFrame(rows.values())
    out.to_csv(path / "final.csv", index=False)
    pd.DataFrame(
        proof,
        columns=[
            "mask",
            "alg",
            "k",
            "line",
            "margin",
            "reason",
            "group",
            "pairs_above",
            "pairs_total",
            "limit",
        ],
    ).to_csv(path / "more_proofs.csv", index=False)
    good = out[out.accepted.eq(True)]
    if len(good):
        selected = min(
            good.to_dict("records"),
            key=lambda r: (r["dim"], r["q"], dr.local(r["mask"])),
        )["mask"]
    else:
        selected = dr.base["mask"]
    pd.DataFrame(
        [
            dict(
                i=dr.i,
                tag=dr.tag,
                selected=selected,
                reduced=bool(len(good)),
                seconds=time.monotonic() - start,
            )
        ]
    ).to_csv(path / "verdict.csv", index=False)
    print(dr.i, dr.tag, len(good), out.status.value_counts().to_dict(), flush=True)
    return selected, bool(len(good))


if __name__ == "__main__":
    for i in map(int, sys.argv[1:] or IDS):
        close(Draw(i, "native"), HERE / "results" / str(i) / "native")
