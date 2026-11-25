from structure12 import *
from independent import generate
from method import selection
import argparse
from time import perf_counter

OUT = HERE / "results"


def save(folder, name, rows):
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True)
    if not isinstance(rows, pd.DataFrame):
        rows = pd.DataFrame(rows)
    dest = d / (name + ".csv")
    tmp = dest.with_suffix(".tmp")
    rows.to_csv(tmp, index=False)
    tmp.replace(dest)


def sample(sc, i):
    rng = np.random.default_rng(np.random.SeedSequence([120412, sc, i]))
    n = 192
    d = 8
    N = [130, 900, 2600][i % 3]
    k = [2, 3, 4, 5, 6, 4, 4, 1][sc - 1]
    if sc == 3:
        z = rng.choice(k, n, p=[0.65, 0.18, 0.10, 0.07])
        z[:k] = np.arange(k)
    else:
        z = np.arange(n) % k
        rng.shuffle(z)
    cent = np.ones((k, d)) / d * 0.35
    cent += 0.65 * np.eye(d)[:k]
    if sc == 4:
        cent[-1] = 0.78 * cent[-2] + 0.22 * cent[-1]
    if sc in (6, 7):
        a = z // 2
        b = z % 2
        contrast = 0.04 if sc == 6 else 0.14
        p = np.tile(
            np.array([0.25, 0.25, 0.18, 0.18, 0.035, 0.035, 0.035, 0.035]), (n, 1)
        )
        p[:, 0] += 0.17 * (2 * a - 1)
        p[:, 1] -= 0.17 * (2 * a - 1)
        p[:, 2] += contrast * (b - 0.5)
        p[:, 3] -= contrast * (b - 0.5)
    elif sc == 8:
        u = rng.random(n)
        p = np.tile(cent[0], (n, 1))
        p[:, 0] -= 0.6 * u
        p[:, 1] += 0.6 * u
        z = None
    else:
        p = cent[z]
    return np.stack([rng.multinomial(N, row) for row in p]), z


def synth(stage, sc, i):
    if stage == "dev":
        c, y, _ = generate(sc, i)
    else:
        c, y = sample(sc, i)
    c, _ = old.canonical(c, list(map(str, range(c.shape[1]))))
    rows, labs = evaluate(c)
    cap = selection(c, base=441000, grid=[3, 5, 8, 12], reps=8)[1]
    sel = modes(rows, cap)
    pp = dip_p(c)
    ans = []
    for m, r in sel.items():
        ans.append(
            dict(
                mode=m,
                sc=sc,
                rep=i,
                **flat(r),
                true_k=len(set(y)) if y is not None else 0,
                ari=old.overlap(y, labs[key(r)])[0] if y is not None else np.nan,
                dip_p=pp,
                reason=setting(rows)[1] if m == "default" else "",
            )
        )
    save(stage, f"{sc}_{i}", ans)


def historic(i):
    code = f"{i:02}"
    f, c, ids = old.data(code)
    c, _ = old.canonical(c, ids)
    rows, labs = evaluate(c)
    cap = selection(c, base=441000, grid=[3, 5, 8, 12], reps=8)[1]
    selected = modes(rows, cap)
    pp = dip_p(c)
    ref = selected["default"]
    save("grid", code, [flat(r) for r in rows])
    save(
        "decisions",
        code,
        [
            dict(
                mode=m,
                **flat(r),
                n=len(c),
                dip_p=pp,
                reason=setting(rows)[1] if m == "default" else "",
            )
            for m, r in selected.items()
        ],
    )
    labels = f[["source_line", "uik"]].copy()
    labels["full"] = labs[key(ref)] + 1
    save("labels", code, labels)
    save(
        "groups",
        code,
        [
            dict(alg=r["alg"], k=r["k"], group=j + 1, n=n, q=q, upper=u)
            for r in rows
            for j, (n, q, u) in enumerate(r["group_data"])
        ],
    )
    # Adjacent differences are computed within each algorithm (no monotonicity constraint).
    frame = pd.DataFrame([flat(r) for r in rows])
    cols = ["c10", "c15", "c20", "q", "sil", "H", "M", "tiny", "single"]
    diffs = frame.groupby("alg")[cols].diff().add_prefix("delta_")
    save("transitions", code, pd.concat([frame[["alg", "k"]], diffs], axis=1))


def outer(i, m, j):
    code = f"{i:02}"
    f, c, ids = old.data(code)
    c, order = old.canonical(c, ids)
    orig = (
        pd.read_csv(OUT / "decisions" / f"{code}.csv").query("mode=='default'").iloc[0]
    )
    orig_y = pd.read_csv(OUT / "labels" / f"{code}.csv").full.to_numpy() - 1
    x = old.draw(c, 8121000 + i * 1000 + j + 100000 * (m == "multi"), m)
    x, _ = old.canonical(x, [ids[t] for t in order])
    rows, labs = evaluate_outer(x, (orig.alg, int(orig.k)))
    opts = {
        "fixed": (orig.alg, int(orig.k)),
        "k_only": key(setting([r for r in rows if r["alg"] == orig.alg])[0]),
        "algorithm_only": key(setting([r for r in rows if r["k"] == orig.k])[0]),
        "joint": key(setting(rows)[0]),
    }
    result = []
    groups = []
    peers = {}
    for mode, ident in opts.items():
        ari, peer, g = chance(orig_y, labs[ident], 91000 + j)
        result.append(
            dict(
                mode=mode,
                model=m,
                rep=j,
                alg=ident[0],
                k=ident[1],
                ari=ari,
                peer=peer.mean(),
                weak=np.mean(peer < 0.5),
                same_k=ident[1] == orig.k,
                same_alg=ident[0] == orig.alg,
            )
        )
        if mode in ("joint", "fixed"):
            groups.extend(dict(mode=mode, group=b + 1, J=v) for b, v in enumerate(g))
            peers[mode] = peer.astype(np.float32)
    token = f"{code}_{m}_{j:02}"
    save("outer", token, result)
    save("outer_groups", token, groups)
    d = OUT / "peers"
    d.mkdir(exist_ok=True)
    np.savez_compressed(d / (token + ".npz"), **peers)


if __name__ == "__main__":
    import sys

    mode, *args = sys.argv[1:]
    if mode in ("fresh", "dev"):
        synth(mode, *map(int, args))
    elif mode == "real":
        historic(int(args[0]))
    else:
        outer(int(args[0]), args[1], int(args[2]))
