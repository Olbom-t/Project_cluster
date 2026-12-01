"""Frozen selectors on the new controls; retain their native decisions."""

from experiment import OUT, FILES, data, old, pd, np, IDS, real_dir
from margin_rule import AREA, exact_search, dimension
from structure12 import evaluate, setting, key
from unittest.mock import patch
import features12, study


def main():
    rows = []
    for i in FILES:
        f, c, names, truth = data(i)
        if i in IDS:
            a = pd.read_csv(AREA / "exhaustive_a/comparison.csv").set_index("id").loc[i]
            assert a.A == 0 and a.TV == 0
            full = old.name(old.atom(len(names)))
            b = (
                pd.read_csv(real_dir(i) / f"B_choices/{i:02}.csv", dtype={"s": str})
                .query("mode=='adaptive'")
                .iloc[0]
            )
            assert b.s == full
            for method in ("GA1", "12.0-D"):
                rows.append(
                    dict(
                        id=i,
                        method=method,
                        mask=full,
                        dim=a.min_dim,
                        k=a.k,
                        alg=a.alg,
                        q=a.q,
                        c10=a.c10,
                    )
                )
            continue
        canon, order = old.canonical(c, names)
        bits = old.atom(len(names))
        # Substitute only generated input and destination. Native B search and confirmation run unmodified.
        folder = OUT / "historical"
        with (
            patch.object(study, "OUT", folder),
            patch.object(features12, "OUT", folder),
            patch.object(
                features12,
                "generate",
                return_value=(c, truth, [(2, 3)] if i == 101 else []),
            ),
        ):
            features12.run(i, synthetic=(i, 0))
        b = (
            pd.read_csv(folder / f"B_synthetic/S{i}_0.csv", dtype={"s": str})
            .query("mode=='adaptive'")
            .iloc[0]
        )
        rows.append(
            dict(
                id=i,
                method="12.0-D",
                mask=b.s,
                dim=b.dim,
                k=b.k,
                alg=b.alg,
                q=b.q,
                c10=b.c10,
                truth_ARI=b.latent,
            )
        )
        admissible = []
        for mask, (ok, _, _, num, den) in exact_search(canon).items():
            if ok and dimension(mask, len(names)) < len(names) - 1:
                rec = old.reconstruct(canon, mask)
                if rec <= 0.02 + 1e-14:
                    admissible.append(
                        (num != 0, dimension(mask, len(names)), num / den, rec, mask)
                    )
        s = min(admissible)[-1] if admissible else bits
        r, l = evaluate(canon, s)
        chosen = setting(r)[0]
        rows.append(
            dict(
                id=i,
                method="GA1",
                mask=old.name(old.remap(s, order)),
                dim=dimension(s, len(names)),
                k=chosen["k"],
                alg=chosen["alg"],
                q=chosen["q"],
                c10=chosen["c10"],
                truth_ARI=old.overlap(truth, l[key(chosen)])[0],
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "controls.csv", index=False)


if __name__ == "__main__":
    main()
