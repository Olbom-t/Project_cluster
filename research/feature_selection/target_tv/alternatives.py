"""Re-evaluate the two pure objectives at their separately selected resolutions."""

from run_tv import *


def test(job):
    i, m, j = job
    path = HERE / "out" / f"{i:02}"
    stem = f"{m}_{j:02}" if m else "native"
    target = path / (stem + "_arms.csv")
    if target.exists():
        return
    _, raw, ids, _, _ = src(i)
    c, order = old.canonical(raw, ids)
    if m:
        c = old.draw(c, 8121000 + i * 1000 + j + 100000 * (m == "multi"), m)
        c, re = old.canonical(c, [ids[x] for x in order])
        order = [order[x] for x in re]
    D = old.exact_matrix(c, old.atom(len(ids)))
    tr = Tree(c[:, np.argsort(order)] / c.sum(1, keepdims=True), D) if m else None
    orig = np.load(path / "solutions.npz")
    orig_picks = select(read(path / "grid.csv").to_dict("records"))
    picks = (
        select(read(path / (stem + "_grid.csv")).to_dict("records"))
        if m
        else orig_picks
    )
    out = []
    for arm in ("C", "Q"):
        r = picks[arm].copy()
        native = orig[arm + str(orig_picks[arm]["k"])]
        if m:
            y, _ = tr.cut(r["k"], arm)
            ar, peer, g = chance(native, y, 91000 + j)
            r.update(
                ari=ar, peer=peer.mean(), weak=(peer < 0.5).mean(), group_J=g.mean()
            )
        else:
            r.update(sil=old.silhouette(D, native, r["k"]))
        out.append(dict(file=i, model=m or "native", rep=j, **r))
    write(target, out)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(
            pool.map(
                test,
                [(i, None, 0) for i in DEV]
                + [
                    (i, m, j)
                    for j in range(16)
                    for m in ("hyper", "multi")
                    for i in DEV
                ],
            )
        )
