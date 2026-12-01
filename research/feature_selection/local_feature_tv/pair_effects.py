"""Whole-file decomposition of the same two nominated positions at fixed structure."""

from experiment import HERE, DEV, src, read, write, old, measures, ProcessPoolExecutor
from local import improve


def pair(i):
    folder = HERE / "results" / f"{i:02}"
    dest = folder / "pair.csv"
    if dest.exists():
        return
    nat = read(folder / "native.csv").query("mode=='fixed'").set_index("arm")
    nom = old.spec(nat.loc["D", "mask"])
    _, raw, ids, _, _ = src(i)
    d = len(ids)
    atom = old.atom(d)
    selected = read(folder / "screen.csv").query("selected").iloc[0]
    a, b = map(lambda i: int(i) - 1, selected["cols"].split(","))
    c, order = old.canonical(raw, ids)
    F = old.exact_matrix(c, atom)
    o = old.order_matrix(F)
    cfg = (nat.loc["A", "start_alg"], int(nat.loc["A", "start_k"]))
    sets = [[a], [b], [a, b], [a, b]]
    rows = []
    metrics = ["q", "c10", "sil", "worst"]
    for op, js in zip(["omit_a", "omit_b", "omit_ab", "merge_ab"], sets):
        drop = {1 << j for j in js}
        s = tuple(
            sorted((set(atom) - drop) | ({sum(drop)} if op == "merge_ab" else set()))
        )
        if s == nom:
            plain, local = nat.loc["C"], nat.loc["D"]
        else:
            W = old.exact_matrix(c, old.backmap(s, order))
            y = old.fit(W, cfg)[0]
            plain = measures(F, o, y)
            _, local, _, _ = improve(F, W, o, y, plain)
        r = dict(file=i, op=op, mask=old.name(s), a=ids[a], b=ids[b], selected=s == nom)
        for k in metrics:
            r["pre_" + k] = plain[k] - nat.loc["A", k]
            r["post_" + k] = local[k] - nat.loc["B", k]
            r["I_" + k] = r["post_" + k] - r["pre_" + k]
        rows.append(r)
    for k in metrics:
        for mode in ("pre", "post"):
            field = mode + "_" + k
            rows[2]["nonadd_" + field] = (
                rows[2][field] - rows[0][field] - rows[1][field]
            )
            rows[3]["merge_minus_omit_" + field] = rows[3][field] - rows[2][field]
    write(dest, rows)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(pair, DEV))
