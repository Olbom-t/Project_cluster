"""Refit dimension leaders on the entire original file."""

from experiments import *


def curves(key):
    folder = OUT / "real" / key
    df = pd.read_csv(folder / "curves.csv", dtype={"spec": str})
    chosen = df[(df.grid == "expanded") & (df.axis.isin([0, 1]))].copy()
    _, c, _ = data(key)
    p = stage_a.shares(c)
    o = ordered(p)
    keys = {(spec(r.spec), r.alg, int(r.k)) for r in chosen.itertuples()}
    keys_sorted = sorted(keys)
    diag = fixed_diag(c, keys_sorted, reps=4, seed=61793301)
    exact = {}
    results = []
    for s, alg, k in keys_sorted:
        y, _ = fit(dist(project(p, s)), (alg, k))
        q = geometry(o, y, k)
        if s not in exact:
            exact[s] = projected_loss(*o[:3], project(p, s))
        ds = diag[s, alg, k]
        results.append(
            dict(
                spec=name(s),
                alg=alg,
                k=k,
                whole_loss=exact[s],
                **{"whole_" + a: b for a, b in compact(q).items()},
                **{
                    "whole_" + a: b for a, b in ds.items() if not a.startswith("group_")
                },
            )
        )
    chosen = chosen.merge(
        pd.DataFrame(results), on=["spec", "alg", "k"], validate="many_to_one"
    )
    save(chosen, folder, "whole_curves")
    print("curves", key, flush=True)


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:]:
        curves(k)
