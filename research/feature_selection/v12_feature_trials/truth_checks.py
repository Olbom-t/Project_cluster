"""Known contrasts and candidate-level sensitivity. Never used in nomination."""

from common_fs import *
from scipy.spatial.distance import squareform


def assess(i, c, names, p, z, candidates, base_labels, base):
    sc = (i - 100) // 6
    d = len(names)
    a, order = old.canonical(c, names)
    u, v = np.triu_indices(len(c), 1)
    tv = pdist(p, "cityblock") / 2
    details = []
    evidence = []
    D = {}
    truth_ari = adjusted_rand_score(z, base_labels) if z is not None else np.nan
    full = dict(s=old.name(old.atom(d)), alg=base.base_alg, k=base.base_k)
    keys = [tuple(full.values())] + list(
        candidates[["s", "alg", "k"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    for s, alg, k in dict.fromkeys(keys):
        mask = old.spec(s)
        if s not in D:
            proj = np.column_stack(
                [p[:, [j for j in range(d) if b >> j & 1]].sum(1) for b in mask]
            )
            dist = pdist(proj, "cityblock") / 2
            D[s] = (old.exact_matrix(a, old.backmap(mask, order)), dist)
        matrix, dist = D[s]
        y = old.fit(matrix, (alg, int(k)))[0]
        loss = (tv - dist).max()
        ar = adjusted_rand_score(z, y) if z is not None else np.nan
        evidence.append(
            dict(
                s=s,
                alg=alg,
                k=k,
                candidate_latent_loss=loss,
                candidate_true_ARI=ar,
                candidate_harm=bool(loss > 0.02 + 1e-12 or ar < truth_ari - 0.02),
            )
        )
        if sc not in [3, 4, 5]:
            continue
        axes = [("внутри семейства", (z[u] // 2 == z[v] // 2) & (z[u] % 2 != z[v] % 2))]
        if sc == 5:
            axes.append(
                ("вторая ось", (z[u] % 2 == z[v] % 2) & (z[u] // 2 != z[v] // 2))
            )
        for axis, different in axes:
            if not different.any():
                continue
            same = z[u] == z[v]
            sep = (y[u[different]] != y[v[different]]).mean()
            keep = (y[u[same]] == y[v[same]]).mean()
            paths = candidates[
                (candidates.s == s)
                & (candidates.alg == alg)
                & (candidates.k == k)
                & (candidates["mode"] == "adaptive")
            ]
            for arm in paths.arm.unique().tolist() + (
                ["full"]
                if s == full["s"] and alg == full["alg"] and k == full["k"]
                else []
            ):
                details.append(
                    dict(
                        file=i,
                        arm=arm,
                        s=s,
                        alg=alg,
                        k=k,
                        axis=axis,
                        n_pairs=different.sum(),
                        retention=(dist[different] / tv[different]).mean(),
                        separated=sep,
                        same_together=keep,
                        balanced=(sep + keep) / 2,
                    )
                )
    return pd.DataFrame(evidence), details


def ablate(candidates):
    rows = []
    for (arm, mode, real), g in candidates.groupby(
        ["arm", "mode", candidates.file < 100]
    ):
        gates = pd.DataFrame(
            dict(
                C10=g.absolute,
                shape=g.cluster,
                NI=g.status.eq("NI"),
                support=g.support,
                benefit=g.benefit,
            )
        )
        all_yes = gates.all(axis=1)
        assert np.array_equal(g.accept, all_yes)
        for gate in gates:
            alt = gates.drop(columns=[gate]).all(axis=1) & ~all_yes
            chosen = g.loc[alt]
            rows.append(
                dict(
                    arm=arm,
                    mode=mode,
                    pop="реальные" if real else "синтетика",
                    gate=gate,
                    extra_candidates=len(chosen),
                    files=chosen.file.nunique(),
                    latent_harms=np.nan
                    if real
                    else int(chosen.candidate_harm.astype(bool).sum()),
                )
            )
    return pd.DataFrame(rows)
