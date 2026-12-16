"""Audit only. Complete small remaining layers of panel-compatible full block partitions.
No feedback into nomination. Reuse layer d-2 certificates only at the actual shared setting.
"""

from integrated import (
    A,
    OUT,
    load,
    labels,
    archive,
    old,
    pd,
    positions,
    LIMIT,
    diameter,
    Bank,
    geometry,
    margins,
    compare,
)
from pilot_tables import counts


def partitions(bits, D):
    if not bits:
        yield ()
        return
    a = bits & -bits
    scope = sum(
        1 << j for j in positions(bits - a) if D[a.bit_length() - 1, j] <= LIMIT
    )
    sub = scope
    while True:
        block = sub + a
        if diameter((block,), D) <= LIMIT:
            for rem in partitions(bits - block, D):
                yield tuple(sorted((block, *rem)))
        if not sub:
            break
        sub = (sub - 1) & scope


def audit(i):
    _, x, *_ = load(i)
    a = archive(i, "native")
    y = labels(a)[0]
    bank = Bank(x, labels(a))
    n = sum(counts(bank.D)[2:-2])
    if not n or n > len(bank.bank):
        return
    cfg = (str(a["alg"]), int(a["k"]))
    d = bank.d
    opts = {s for s in partitions((1 << d) - 1, bank.D) if 2 <= len(s) < d - 1}
    assert len(opts) == n
    near = A / f"cm1_near/results/{i}/native"
    proofs = pd.concat(
        [pd.read_csv(near / p) for p in ["proofs.csv", "more_proofs.csv"]]
    )
    cert = proofs[(proofs.k == cfg[1]) & (proofs.alg == cfg[0])]
    opts.update(s for s in partitions((1 << d) - 1, bank.D) if len(s) == d - 1)
    use = cert[cert["mask"].isin([old.name(s) for s in opts - set(bank.bank)])]
    use.to_csv(OUT / str(i) / "certificates.csv", index=False)
    rest = opts - set(bank.bank) - {old.spec(s) for s in use["mask"]}
    saved = OUT / str(i) / "audit.csv"
    cache = pd.read_csv(saved) if saved.exists() else pd.DataFrame()
    if not cache.empty:
        rest -= set(cache["mask"].map(old.spec))
    if not rest:
        return
    bank.bank = {
        s: dict(dim=len(s) - 1, diam=diameter(s, bank.D), sources=["audit"])
        for s in sorted(rest)
    }
    F = old.exact_matrix(x, old.atom(d))
    mult = int(pd.read_csv(OUT / str(i) / "control.csv").mult.iloc[0]) + n
    df, _ = compare(x, y, cfg, F, geometry(F, y), margins(F, y), bank, mult)
    pd.concat([cache, df.drop(columns=["winner"])], ignore_index=True).to_csv(
        saved, index=False
    )
    print(df[["blocks", "failures", "unrepaired"]].to_string(index=False))


if __name__ == "__main__":
    audit(7)
