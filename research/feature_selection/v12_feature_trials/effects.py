"""Paired conditional effects relative to the same full partition settings."""

from common_fs import *
from concurrent.futures import ProcessPoolExecutor, as_completed


def effect(i):
    _, counts, names, truth, z = load(i)
    c, order = old.canonical(counts, names)
    d = c.shape[1]
    atom = old.atom(d)
    bits = set(atom)
    F = old.exact_matrix(c, atom)
    o = old.order_matrix(F)
    ref = read("summary", i, "B0").iloc[0]
    bk = (ref.base_alg, int(ref.base_k))
    by = old.fit(F, bk)[0]
    bs = old.silhouette(F, by, bk[1])
    ops = {tuple(sorted(bits - {bit})): "omit_one" for bit in atom}
    ops.update(extra(c))
    out = []
    values = {}
    for s, op in ops.items():
        y = old.fit(old.exact_matrix(c, s), bk)[0]
        geo = old.geometry(o, y, bk[1], True)
        mask = old.remap(s, order)
        merged = [b for b in mask if b.bit_count() > 1]
        missing = ((1 << d) - 1) ^ sum(mask)
        names_used = " | ".join(
            " + ".join(names[j] for j in range(d) if b >> j & 1)
            for b in merged + ([missing] if missing else [])
        )
        row = dict(
            file=i,
            s=old.name(mask),
            operation=op,
            features=names_used,
            dim=old.coords(s, d),
            delta_Q=geo["q"] - ref.base_Q,
            delta_C=geo["c10"] - ref.base_C,
            delta_sil=old.silhouette(F, y, bk[1]) - bs,
            ARI_base=old.overlap(by, y)[0],
        )
        if truth is not None:
            v = np.column_stack(
                [truth[:, [j for j in range(d) if b >> j & 1]].sum(1) for b in mask]
            )
            row["latent_loss"] = float(
                (pdist(truth, "cityblock") - pdist(v, "cityblock")).max() / 2
            )
            row["true_ARI_change"] = (
                adjusted_rand_score(z, y) - adjusted_rand_score(z, by)
                if z is not None
                else np.nan
            )
        values[s] = row
        out.append(row)
    for s, row in values.items():
        if row["operation"] == "omit_pair":
            pieces = [tuple(sorted(bits - {b})) for b in bits - set(s)]
        elif row["operation"] == "two_merges":
            pieces = [
                tuple(sorted({v for v in bits if not (v & b)} | {b}))
                for b in s
                if b.bit_count() > 1
            ]
        else:
            continue
        for col in ("delta_Q", "delta_C", "delta_sil"):
            row["interaction_" + col] = row[col] - sum(values[p][col] for p in pieces)
    write(OUTPUT / "effects" / f"{i:02}.csv", out)
    return i


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        for task in as_completed(
            [
                pool.submit(effect, i)
                for i in IDS
                if not (OUTPUT / "effects" / f"{i:02}.csv").exists()
            ]
        ):
            print("conditional", task.result(), flush=True)
