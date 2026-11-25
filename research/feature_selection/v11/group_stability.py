from experiments11 import *
import time


def run(key):
    f, x, ids = data(key)
    c, order = canonical(x, ids)
    bits = atom(c.shape[1])
    full = exact_matrix(c, bits)
    o = order_matrix(full)
    original = pd.read_csv(OUT / "historical" / (key + ".csv"), dtype={"s": str})
    w = {
        r.kind: (backmap(spec(r.s), order), r.alg, int(r.k))
        for r in original.itertuples()
    }
    ref = w["base"]
    keys = set(w.values()) | {(bits, *k[1:]) for k in w.values()}
    z = {k: fit(exact_matrix(c, k[0]), k[1:])[0] for k in keys}
    q = {k: geometry(o, y, k[2])["q"] for k, y in z.items()}
    rows = []
    status = []
    for h, m in enumerate(v.MODELS):
        ar = {k: [] for k in keys}
        gj = {k: [] for k in keys}
        pj = {k: [] for k in keys}
        for i in range(12):
            cnt = draw(c, 88049001 + 1000 * h + i, m)
            for s in sorted({k[0] for k in keys}):
                D = exact_matrix(cnt, s)
                for alg in ("medoids", "hierarchy"):
                    ks = sorted(k[2] for k in keys if k[:2] == (s, alg))
                    if ks:
                        for (_, k), (zz, _) in v.fit_grid(D, ks, [alg]):
                            a = (s, alg, k)
                            val, p, g = overlap(z[a], zz)
                            ar[a].append(val)
                            gj[a].append(g)
                            pj[a].append(np.nan_to_num(p))
        for kind, a in w.items():
            same = (bits, *a[1:])
            effect = np.subtract(ar[a], ar[same])
            retune = np.subtract(ar[same], ar[ref])
            rows.append(
                dict(
                    kind=kind,
                    model=m,
                    s=name(remap(a[0], order)),
                    alg=a[1],
                    k=a[2],
                    fixed_parameter_effect_Q=q[a] - q[same],
                    retuning_Q=q[same] - q[ref],
                    joint_Q=q[a] - q[ref],
                    ari=np.mean(ar[a]),
                    base_ari=np.mean(ar[ref]),
                    fixed_parameter_effect_ARI=effect.mean(),
                    retuning_ARI=retune.mean(),
                    joint_ARI=(effect + retune).mean(),
                    se_joint=np.std(effect + retune, ddof=1) / np.sqrt(12),
                    weak_precincts=(np.mean(pj[a], 0) < 0.5).mean(),
                )
            )
            for j, val in enumerate(np.mean(gj[a], 0)):
                status.append(
                    dict(
                        kind=kind,
                        model=m,
                        group=j + 1,
                        J=val,
                        n=int(np.sum(z[a] == j)),
                        weak_in_group=(np.mean(pj[a], 0)[z[a] == j] < 0.5).mean(),
                    )
                )
    save("decomposition", key, rows)
    save("group_stability", key, status)


if __name__ == "__main__":
    keys = sys.argv[1:]
    while keys:
        for key in keys[:]:
            if (OUT / "historical" / (key + ".csv")).exists():
                run(key)
                keys.remove(key)
        if keys:
            time.sleep(4)
