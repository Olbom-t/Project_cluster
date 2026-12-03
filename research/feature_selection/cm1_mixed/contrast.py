"""Bidirectional full-TV controls and traceable local examples on the same five files."""

from assignment_audit import (
    HERE,
    IDS,
    Draw,
    old,
    ext,
    read,
    np,
    pd,
    flags,
    groupinfo,
    TAU,
    TOL,
)


def run(i):
    folder = HERE / "results" / str(i)
    t = read(folder / "audit.csv").query("source=='prior_adaptive'")
    v = t[t.failed == "individual"].sort_values(["q", "mask"])
    if v.empty:
        v = t.sort_values(["q", "mask"])
    s = v.iloc[0]
    dr = Draw(i, "native")
    F, y, m = dr.F, dr.y, dr.core_margin
    W = old.exact_matrix(dr.c, dr.local(s["mask"]))
    z = old.fit(W, (s.alg, int(s.k)))[0]
    a, b = ext.margins(F, z), ext.margins(W, z)
    _, sy, qy = groupinfo(F, y)
    _, sz, qz = groupinfo(F, z)
    w = flags(m, a, b)
    count, res = ext.assignments(F, W, y, z, m)
    w[np.array(res, dtype=int)] = False
    assert w.sum() == s.rejected
    f, fr = ext.assignments(F, F, y, z, m)
    r, rr = ext.assignments(F, F, z, y, a)
    joint = np.bincount(y * (z.max() + 1) + z)[y * (z.max() + 1) + z]
    changed = (joint != sy) | (joint != sz)
    candidates = {
        "утрата поддержки в полном TV и рост локального Q90": w
        & (m > TAU)
        & (a <= TOL)
        & (qz > qy + 0.01 + TOL),
        "разный знак с запасом выше 2 п. п.": w
        & (((a > TAU) & (b <= TOL)) | ((b > TAU) & (a <= TOL))),
        "защищённое переназначение с улучшением Q90": changed
        & ~w
        & (a > TAU)
        & (b > TAU)
        & (qz <= qy - 0.01 + TOL),
        "индивидуальный отказ при улучшении локального Q90": w
        & (qz <= qy - 0.01 + TOL),
    }
    log = []
    for reason, ok in candidates.items():
        ids = np.flatnonzero(ok)
        if len(ids):
            h = ids[0]
            log.append(
                dict(
                    id=i,
                    mask=s["mask"],
                    kind=reason,
                    line=dr.f.source_line.iloc[h],
                    uik=dr.f.uik.iloc[h],
                    base_group=y[h] + 1,
                    new_group=z[h] + 1,
                    base_margin=m[h],
                    full_margin=a[h],
                    reduced_margin=b[h],
                    base_local_Q90=qy[h],
                    new_local_Q90=qz[h],
                    shared_peers=joint[h] - 1,
                    former_peers=sy[h] - 1,
                    new_peers=sz[h] - 1,
                )
            )
    row = dict(
        id=i,
        mask=s["mask"],
        alg=s.alg,
        k=s.k,
        q=s.q,
        base_q=s.base_q,
        forward_full=f - len(fr),
        reverse_full=r - len(rr),
        forward_projected=count - len(res),
        same_cfg_full=s.same_config_full_bad,
    )
    return row, log


if __name__ == "__main__":
    rows = []
    log = []
    for i in IDS:
        r, l = run(i)
        rows.append(r)
        log.extend(l)
    pd.DataFrame(rows).to_csv(HERE / "results" / "direction.csv", index=False)
    pd.DataFrame(log).to_csv(HERE / "results" / "examples.csv", index=False)
