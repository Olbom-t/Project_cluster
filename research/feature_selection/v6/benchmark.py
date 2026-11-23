"""Compare old and new resolution rules with identical precincts and perturbations."""

import sys, json
from model import (
    KEYS,
    MODELS,
    assess,
    distributions,
    draw,
    np,
    old,
    path,
    pd,
    peer_average,
    read,
    save,
    shares,
)


def run(tables, key):
    f, c, p, _ = read(tables, key)
    _, te = old.split(len(c))
    out = path(key)
    archived = json.loads((old.ROOT / "results" / key / "locked.json").read_text())
    rows = []
    differences = []
    for tag, ix in [("hold", te), ("all", np.arange(len(c)))]:
        ct = c[ix]
        F = old.dist(p[ix])
        a, k = archived["algorithm"], archived["k"]
        y, md = old.fit(F, k, a)
        q = assess(F, y, md)
        latest = pd.read_csv(out / (tag + "_repeats.csv")).query('spec=="full"')
        for model in MODELS:
            count = 32 if tag == "hold" else 24
            draws = []
            peers = []
            conf = []
            for rep in range(count):
                seed = (
                    (180000 if tag == "hold" else 210000)
                    + 10000 * (model == "multi")
                    + rep
                )
                z = shares(draw(ct, seed, model))
                yy, _ = old.fit(old.dist(z), k, a)
                ari, m, pj, j = distributions(y, yy)
                draws.append(ari)
                peers.append(pj)
                conf.append(m)
            ref = latest[latest.model == model].sort_values("rep").ari.to_numpy()
            delta = ref - np.array(draws)
            for rep, v in enumerate(delta):
                differences.append(
                    dict(
                        stage=tag,
                        model=model,
                        rep=rep,
                        new_minus_old=v,
                        ari_old=draws[rep],
                    )
                )
            foo = peer_average(np.stack(peers))
            rows.append(
                dict(
                    stage=tag,
                    model=model,
                    algorithm=a,
                    k=k,
                    ari=np.mean(draws),
                    new_minus_old=delta.mean(),
                    weak=np.mean(np.mean(conf, axis=0) < 0.8),
                    peerweak=np.mean(foo[np.isfinite(foo)] < 0.5),
                    **q
                )
            )
    save(out / "same_seed_v5.csv", rows)
    save(out / "same_seed_v5_draws.csv", differences)


if __name__ == "__main__":
    for key in KEYS:
        run(sys.argv[1], key)
