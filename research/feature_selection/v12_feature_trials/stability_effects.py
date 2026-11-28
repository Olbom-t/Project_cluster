"""Conditional, fixed-structure ARI contrasts on the historical screening panel."""

from common_fs import *
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_file(i):
    _, raw, names, _, _ = load(i)
    c, order = old.canonical(raw, names)
    ix = old.panel(len(c), 384)
    a = c[ix]
    full = old.atom(c.shape[1])
    ref = read("summary", i, "B0").iloc[0]
    ident = ref.base_alg, int(ref.base_k)
    ops = pd.read_csv(OUTPUT / "effects" / f"{i:02}.csv", dtype={"s": str})
    bank = [old.backmap(old.spec(s), order) for s in ops.s] + [full]
    observed = [old.fit(old.exact_matrix(a, s), ident)[0] for s in bank]
    deltas = {}
    for h, model in enumerate(("hyper", "multi")):
        scores = np.empty((12, len(bank)))
        for j in range(12):
            x = old.draw(a, 87000000 + 2500 * i + 1000 * h + j, model)
            for k, s in enumerate(bank):
                y = old.fit(old.exact_matrix(x, s), ident)[0]
                scores[j, k] = old.overlap(observed[k], y)[0]
        deltas[model] = scores - scores[:, -1, None]
    rows = []
    idx = {s: j for j, s in enumerate(bank)}
    bits = set(full)
    for j, row in enumerate(ops.itertuples()):
        s = bank[j]
        pieces = []
        if row.operation == "omit_pair":
            pieces = [tuple(sorted(bits - {b})) for b in bits - set(s)]
        if row.operation == "two_merges":
            pieces = [
                tuple(sorted({v for v in bits if not v & b} | {b}))
                for b in s
                if b.bit_count() > 1
            ]
        new = dict(
            file=i,
            s=row.s,
            operation=row.operation,
            features=row.features,
            n=len(a),
            pairs=12,
            alg=ident[0],
            k=ident[1],
        )
        for model, diffs in deltas.items():
            v = diffs[:, j]
            new["delta_" + model] = v.mean()
            new["se_" + model] = v.std(ddof=1) / np.sqrt(len(v))
            if pieces:
                interaction = v - sum(diffs[:, idx[p]] for p in pieces)
                new["interaction_" + model] = interaction.mean()
                new["se_interaction_" + model] = interaction.std(ddof=1) / np.sqrt(
                    len(v)
                )
        rows.append(new)
    write(OUTPUT / "panel_stability" / f"{i:02}.csv", rows)
    return i


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        for job in as_completed(
            [
                pool.submit(run_file, i)
                for i in IDS
                if not (OUTPUT / "panel_stability" / f"{i:02}.csv").exists()
            ]
        ):
            print("panel", job.result(), flush=True)
