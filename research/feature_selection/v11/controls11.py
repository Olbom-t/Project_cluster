"""Historically proposed compositions are matched by dataset and tested outside selection."""

from experiments11 import *


def compare(key):
    if not eligible():
        raise RuntimeError("Synthetic validation required")
    _, c, ids = data(key)
    old = pd.read_csv(
        ROOT.parent / "v9/results/closure.csv", dtype={"key": str, "s": str}
    )
    configs = [
        (spec(r.s), r.algorithm, int(r.k), r.base_algorithm, int(r.base_k))
        for r in old[(old.key == key) & old.cluster_pass].itertuples()
    ]
    if key == "07":
        configs = [(spec("5844.10539"), "medoids", 8, "hierarchy", 20)]
    if not configs:
        return
    c, order = canonical(c, ids)
    bits = atom(c.shape[1])
    pi = panel(len(c), 256)
    configs = [(backmap(s, order), alg, k, ba, bk) for s, alg, k, ba, bk in configs]
    arms = set()
    for s, a, k, b, l in configs:
        arms.update([(s, a, k), (bits, b, l), (bits, a, k)])
    z = {}
    full_metrics = []
    for scope, ix in [("whole", np.arange(len(c))), ("panel", pi)]:
        o = order_matrix(exact_matrix(c[ix], bits))
        for a in arms:
            z[scope, a] = fit(exact_matrix(c[ix], a[0]), a[1:])[0]
            g = geometry(o, z[scope, a], a[2])
            full_metrics.append(
                dict(
                    scope=scope,
                    s=name(remap(a[0], order)),
                    alg=a[1],
                    k=a[2],
                    q=g["q"],
                    **{l: g[l] for l in ("c5", "c10", "c15", "c20")},
                )
            )
    rows = []
    for h, m in enumerate(v.MODELS):
        for i in range(32):
            x = draw(c, 152830001 + h * 10000 + i, m)
            for scope, ix in [("whole", np.arange(len(c))), ("panel", pi)]:
                scores = {}
                for a in arms:
                    zz = fit(exact_matrix(x[ix], a[0]), a[1:])[0]
                    ar, p, _ = overlap(z[scope, a], zz)
                    scores[a] = np.array([ar, np.nan_to_num(p).mean()])
                for s, a, k, b, l in configs:
                    for tag, ak in [("same", (bits, a, k)), ("retuned", (bits, b, l))]:
                        diff = scores[s, a, k] - scores[ak]
                        rows.append(
                            dict(
                                scope=scope,
                                comparison=tag,
                                model=m,
                                rep=i,
                                case=name(remap(s, order)),
                                alg=a,
                                k=k,
                                base_alg=ak[1],
                                base_k=ak[2],
                                baseARI=scores[ak][0],
                                altARI=scores[s, a, k][0],
                                deltaARI=diff[0],
                                delta_peer=diff[1],
                            )
                        )
    save("historical_controls", key, rows)
    save("control_quality", key, full_metrics)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        compare(key)
