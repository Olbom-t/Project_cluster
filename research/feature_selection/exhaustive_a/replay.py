"""Re-select A at every archived external draw and reuse identical 12.0-D fits."""

from inputs import HERE, IDS, src, old, pd, np, real_dir
from solver import exact_search, dimension
from structure12 import evaluate_outer, setting, key, chance


def main():
    assert pd.read_csv(HERE / "summary.csv").TV.eq(0).all(), (
        "This comparison reuses native full-profile labels."
    )
    records = []
    for i in IDS:
        f, c, names, _, _ = src(i)
        data, order = old.canonical(c, names)
        full = old.atom(len(names))
        labels = pd.read_csv(real_dir(i) / f"labels/{i:02}.csv")
        assert (
            np.array_equal(labels.source_line, f.source_line)
            and labels.full.notna().all()
        )
        for model in ["hyper", "multi"]:
            for rep in range(16):
                seed = 8121000 + i * 1000 + 100000 * (model == "multi") + rep
                x = old.draw(data, seed, model)[:, np.argsort(order)]
                tests = exact_search(x)
                pool = []
                for s, (ok, _, _, num, den) in tests.items():
                    if ok and dimension(s, len(names)) < len(names) - 1:
                        rec = old.reconstruct(x, s)
                        pool.append((s, num / den, rec))
                passed = [v for v in pool if v[2] <= 0.02 + 1e-14]
                # Resolve ties in the historical canonical column order of this draw.
                xc, perm = old.canonical(x, names)
                selected = (
                    min(
                        passed,
                        key=lambda r: (
                            r[1] != 0,
                            dimension(r[0], len(names)),
                            r[1],
                            r[2],
                            old.backmap(r[0], perm),
                        ),
                    )[0]
                    if passed
                    else full
                )
                base = (
                    pd.read_csv(real_dir(i) / f"outer/{i:02}_{model}_{rep:02}.csv")
                    .query("mode=='joint'")
                    .iloc[0]
                )
                cfg = (base.alg, int(base.k))
                if selected == full:
                    ari, peer, weak = base.ari, base.peer, base.weak
                else:
                    rows, labs = evaluate_outer(xc, cfg, old.backmap(selected, perm))
                    cfg = key(setting(rows)[0])
                    ari, peers, _ = chance(
                        labels.full.to_numpy() - 1, labs[cfg], 91000 + rep
                    )
                    peer, weak = peers.mean(), (peers < 0.5).mean()
                records.append(
                    dict(
                        id=i,
                        model=model,
                        rep=rep,
                        seed=seed,
                        TV=len(pool),
                        A=len(passed),
                        s=old.name(selected),
                        same_as_native=selected == full,
                        alg=cfg[0],
                        k=cfg[1],
                        ARI=ari,
                        J=peer,
                        weak=weak,
                        ARI_base=base.ari,
                    )
                )
    pd.DataFrame(records).to_csv(HERE / "replays.csv", index=False)


if __name__ == "__main__":
    main()
