"""Fresh locked head-to-head, full profile only. Rows in the holdout are reused."""

import json, sys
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
    out = path(key)
    archive = json.loads((old.ROOT / "results" / key / "locked.json").read_text())
    pilot = json.loads((out / "stageA.json").read_text())["models"]["full"]
    deeper = pd.read_csv(out / "precision.csv").query('phase=="tune" and R==32')
    choices = {
        "v5": (archive["algorithm"], archive["k"]),
        "pilot": (pilot["algorithm"], pilot["k"]),
    }
    for r in deeper.itertuples():
        choices["deep" + str(r.stream)] = (r.algorithm, r.k)
    (out / "anchor_lock.json").write_text(json.dumps(choices, indent=2))
    _, c, p, _ = read(tables, key)
    _, te = old.split(len(p))
    rows = []
    for phase, ix in [("hold", te), ("all", np.arange(len(c)))]:
        F = old.dist(p[ix])
        base = {}
        for a, k in set(choices.values()):
            y, m = old.fit(F, k, a)
            base[a, k] = (y, assess(F, y, m))
        for model in MODELS:
            data = {ident: [] for ident in base}
            for r in range(32):
                q = shares(
                    draw(
                        c[ix],
                        945000
                        + 1000 * int(phase == "all")
                        + 10000 * int(model == "multi")
                        + r,
                        model,
                    )
                )
                D = old.dist(q)
                for (a, k), (y, _) in base.items():
                    z, _ = old.fit(D, k, a)
                    data[a, k].append(distributions(y, z))
            for label, ident in choices.items():
                metrics = data[ident]
                ari = np.array([r[0] for r in metrics])
                diff = ari - np.array([r[0] for r in data[choices["v5"]]])
                rng = np.random.default_rng(4477)
                means = rng.choice(diff, (20000, len(diff))).mean(1)
                lo, hi = np.quantile(
                    means,
                    [
                        0.05 / (2 * max(1, len(base) - 1)),
                        1 - 0.05 / (2 * max(1, len(base) - 1)),
                    ],
                )
                peers = peer_average(np.array([r[2] for r in metrics]))
                rows.append(
                    dict(
                        phase=phase,
                        label=label,
                        algorithm=ident[0],
                        k=ident[1],
                        model=model,
                        ari=ari.mean(),
                        delta=diff.mean(),
                        lower=lo,
                        upper=hi,
                        peerweak=np.mean(peers[np.isfinite(peers)] < 0.5),
                        **base[ident][1]
                    )
                )
    save(out / "anchors.csv", rows)


if __name__ == "__main__":
    for key in KEYS:
        run(sys.argv[1], key)
