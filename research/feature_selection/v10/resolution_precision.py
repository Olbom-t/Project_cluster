"""Replicate the resolution grid with more inner perturbations on a fixed panel."""

from experiments import *


def assess(key):
    _, c, _ = data(key)
    tr = Trial(c)
    states = {tr.bits}
    if key in ("09", "12"):
        prev = pd.read_csv(
            OLD / "results" / "closure.csv", dtype={"key": str, "s": str}
        )
        states.update(
            spec(x) for x in prev.loc[(prev.key == key) & prev.cluster_pass, "s"]
        )
    out = []
    for s in sorted(states):
        gr = tr.stage(s)
        series = np.empty((2, 12, len(gr)))
        for h, m in enumerate(v.MODELS):
            series[h, 0] = [r["HM"[h]] for r in gr]
            for i in range(1, 12):
                x = stage_a.shares(stage_a.draw(tr.a, tr.seed + 100000 * h + i, m))
                series[h, i] = [
                    overlap(r["y"], y)[0]
                    for r, (_, (y, _)) in zip(
                        gr, v.fit_grid(dist(project(x, s)), tr.ks)
                    )
                ]
        for reps in (1, 3, 8, 12):
            means = series[:, :reps].mean(1)
            choices = [dict(r, H=means[0, i], M=means[1, i]) for i, r in enumerate(gr)]
            chosen = select_grid(choices)
            gg = tr.full(chosen)
            out.append(
                dict(
                    **record(chosen, tr.d),
                    reps=reps,
                    whole_q=gg["q"],
                    whole_c10=gg["c10"],
                    H=chosen["H"],
                    M=chosen["M"],
                )
            )
    save(out, OUT / "precision", key)


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:]:
        assess(k)
