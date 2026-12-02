"""Diagnostic NI of candidates failing *only* absolute quality and relative gain.
Never modifies deployment or the search. Reuse the same 2+2 full selection replays.
"""

from study_cm import FILES, OUT, data, old, np, pd, confirm, dimension
from expand import bank, screen


def main():
    rows = []
    for i in FILES:
        path = OUT / str(i)
        raw_table = pd.read_csv(path / "native.csv", dtype={"mask": str})
        if "failed" not in raw_table or not raw_table.failed.eq("quality_path").any():
            continue
        _, raw, names, _ = data(i)
        for tag in ["native", "hyper_00", "hyper_01", "multi_00", "multi_01"]:
            t = pd.read_csv(path / (tag + ".csv"), dtype={"mask": str})
            if "failed" not in t:
                continue
            opts = t[t.failed.eq("quality_path")]
            if opts.empty:
                continue
            c, order = old.canonical(raw, names)
            if tag != "native":
                m, j = tag.split("_")
                x = old.draw(
                    c, 8121000 + i * 1000 + int(j) + 100000 * (m == "multi"), m
                )[:, np.argsort(order)]
                c, order = old.canonical(x, names)
            bits = old.atom(len(names))
            b = t[t.test == "baseline"].iloc[0]
            cfg = (b.alg, int(b.k))
            y = old.fit(old.exact_matrix(c, bits), cfg)[0]
            tests = {}
            for _, r in opts.iterrows():
                s = old.backmap(old.spec(r["mask"]), order)
                ident = (r.alg, int(r.k))
                z = old.fit(old.exact_matrix(c, s), ident)[0]
                tests[s] = (ident, z)
            mult = (
                len(pd.read_csv(path / "coverage.csv"))
                if len(names) == 4 or tag == "native"
                else len(bank(c, screen(c, y)[0]))
            )
            for s, r in confirm(c, cfg, y, tests, mult).items():
                rows.append(
                    dict(
                        id=i,
                        tag=tag,
                        mask=old.name(old.remap(s, order)),
                        dim=dimension(s, len(names)),
                        **r,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "conditional.csv", index=False)


if __name__ == "__main__":
    main()
