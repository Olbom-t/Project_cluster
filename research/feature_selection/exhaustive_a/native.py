from inputs import HERE, src, old, pd, IDS
from solver import exact_search, dimension, family_size
from time import perf_counter


def main():
    frontier, summary, solutions, features = [], [], [], []
    for i in IDS:
        f, c, names, _, _ = src(i)
        d = len(names)
        for j, name in enumerate(names):
            features.append(dict(id=i, position=j + 1, bit=1 << j, name=name))
        start = perf_counter()
        tested = exact_search(c)
        accepted = []
        for s, (ok, left, right, num, den) in sorted(tested.items()):
            dim = dimension(s, d)
            entry = dict(
                id=i,
                s=old.name(s),
                dimension=dim,
                tv_ok=ok,
                source_line_i=int(f.source_line.iloc[left]),
                source_line_j=int(f.source_line.iloc[right]),
                numerator=num,
                denominator=den,
                loss=num / den,
                statistic="maximum" if ok else "rejecting_pair",
            )
            frontier.append(entry)
            if ok and dim < d - 1:
                rec = old.reconstruct(c, s)
                accepted.append(
                    dict(**entry, reconstruction=rec, A_ok=rec <= 0.02 + 1e-14)
                )
        solutions.extend(accepted)
        summary.append(
            dict(
                id=i,
                n=len(c),
                d=d,
                family=family_size(d),
                visited=len(tested),
                visited_reduced=sum(dimension(s, d) < d - 1 for s in tested),
                TV=len(accepted),
                A=sum(r["A_ok"] for r in accepted),
                min_dim=min([d - 1] + [r["dimension"] for r in accepted]),
                seconds=perf_counter() - start,
            )
        )
        print(summary[-1], flush=True)
    for name, rows in [
        ("frontier", frontier),
        ("summary", summary),
        ("solutions", solutions),
        ("features", features),
    ]:
        pd.DataFrame(
            rows,
            columns=None
            if rows
            else ["id", "s", "dimension", "loss", "reconstruction", "A_ok"],
        ).to_csv(HERE / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
