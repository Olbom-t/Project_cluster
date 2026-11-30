from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from model_mv import select, np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "type_definition"))
from td1_runs import old, generate, evaluate, setting, key, pd, write
from sklearn.metrics import adjusted_rand_score as ari


def worst(z, y):
    tab = pd.crosstab(z, y).to_numpy()
    return (tab / (tab.sum(1)[:, None] + tab.sum(0) - tab)).max(1).min()


def job(args):
    sc, n, j, alt = args
    dest = HERE / ("raw_alt" if alt else "raw") / f"{sc}_{n}_{j:02}.csv"
    if dest.exists():
        return
    parts = [
        generate(sc, 4 * j + b, (79000 if alt else 78000) + n) for b in range(n // 100)
    ]
    c = np.vstack([r[0] for r in parts])
    p = np.vstack([r[1] for r in parts])
    z = None if sc == 14 else np.concatenate([r[2] for r in parts])
    # Design sequesters the known-k arm. Automatic search always uses 2,3,4.
    k = 4 if sc in (10, 11, 13) else 2
    atom = tuple(range(c.shape[1]))
    rng = np.random.default_rng(71000 + 1000 * sc + j + n)
    repeat = np.stack([rng.multinomial(int(t), w) for t, w in zip(c.sum(1), p)])
    h = old.draw(c, 900000 + sc * 5000 + n + j, "hyper")
    out = select(c, k, alt)
    rr = select(repeat, k, alt)
    hh = select(h, k, alt)
    cc, order = old.canonical(c, [str(i) for i in atom])
    fullD = old.exact_matrix(cc, old.atom(len(atom)))
    geom = old.order_matrix(fullD)
    fixed_alg = "medoids" if sc in (0, 3) else "hierarchy"
    cache = {}

    def downstream(mask, mode):
        ident = mask, mode
        if ident not in cache:
            s = old.backmap(tuple(1 << i for i in mask), order)
            if mode == "known":
                D = old.exact_matrix(cc, s)
                y = old.fit(D, (fixed_alg, k))[0]
                a = fixed_alg
            else:
                grid, labels = evaluate(cc, s)
                ref = setting(grid)[0]
                y = labels[key(ref)]
                a = ref["alg"]
            g = old.geometry(geom, y, len(np.unique(y)), True)
            cache[ident] = (
                y,
                dict(
                    alg=a,
                    k=len(np.unique(y)),
                    ARI=ari(z, y) if z is not None else np.nan,
                    J=worst(z, y) if z is not None else np.nan,
                    **{key: g[key] for key in ("q", "c5", "c10", "c15", "c20")},
                    loss=old.losses(cc, s)["maxloss"] if mask != atom else 0,
                ),
            )
        return cache[ident]

    rows = []
    for mode in ("known", "auto"):
        for method in (
            "full",
            *(["Rotated", "Single"] if alt else ["MV1", "GaussianNull"]),
            "OL1_locked",
            "mean_pair",
        ):
            if method == "OL1_locked" and sc not in (3, 5):
                continue
            info = {}
            if (method, mode) in out:
                r = out[method, mode].copy()
                y = r.pop("y")
                mask = r.pop("mask")
                info = dict(
                    **r,
                    same=rr[method, mode]["mask"] == mask,
                    sameH=hh[method, mode]["mask"] == mask,
                    same_model=(
                        rr[method, mode]["support"] == r["support"]
                        and rr[method, mode]["axes"] == r["axes"]
                        and rr[method, mode]["nom_k"] == r["nom_k"]
                    ),
                    mix_ARI=ari(z, y) if y is not None and z is not None else np.nan,
                    mix_J=worst(z, y) if y is not None and z is not None else np.nan,
                )
            elif method == "full":
                mask = atom
            elif method == "OL1_locked":
                mask = (0, 1)
            else:
                mask = tuple(sorted(np.argsort((c / c.sum(1)[:, None]).mean(0))[-2:]))
            labels, g = downstream(mask, mode)
            rows.append(
                dict(
                    sc=sc,
                    n=n,
                    rep=j,
                    mode=mode,
                    method=method,
                    mask=".".join(str(i + 1) for i in mask),
                    reduced=mask != atom,
                    **g,
                    **info,
                )
            )
            if method == ("Rotated" if alt else "MV1"):
                target = HERE / ("labels_alt" if alt else "labels") / dest.name
                if mode == "known":
                    lab = pd.DataFrame({"row": np.arange(n) + 1, "known": labels + 1})
                else:
                    lab["primary"] = labels + 1
                    write(target, lab)
    write(dest, rows)


if __name__ == "__main__":
    jobs = [
        (sc, n, j, "alt" in sys.argv)
        for j in range(32)
        for sc in (3, 5, 0, 10, 11, 13, 14)
        for n in ((100, 400) if sc in (3, 5) else (100,))
    ]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(job, jobs))
