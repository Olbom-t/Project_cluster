"""Conditional Monte Carlo calibration from actual paired full-file perturbation effects."""

from distances import *
from scipy.stats import t


def donor(sc, i, k):
    c, y, b = development(sc, i)
    s = truth_state(c.shape[1], b)
    full = atom(c.shape[1])
    labels = [fit(exact_matrix(c, z), ("medoids", k))[0] for z in (full, s)]
    rows = []
    for h, m in enumerate(v.MODELS):
        for rep in range(96):
            a = stage_a.draw(c, 80071201 + 10000 * h + rep, m)
            vals = []
            for ss, z in zip((full, s), labels):
                zz = fit(exact_matrix(a, ss), ("medoids", k))[0]
                ari, p, _ = overlap(z, zz)
                vals.append(np.array([ari, np.nan_to_num(p).mean()]))
            rows.append(
                dict(
                    h=h,
                    rep=rep,
                    ari=(vals[1] - vals[0])[0],
                    peer=(vals[1] - vals[0])[1],
                )
            )
    save("power_donors", f"{dataset_key(sc, i)}-k{k}", rows)


def experiment():
    rng = np.random.default_rng(628341)
    rows = []
    for f in sorted((OUT / "power_donors").glob("*-k*.csv")):
        d = pd.read_csv(f)
        samples = np.column_stack(
            [d.loc[d.h == h, ["ari", "peer"]].to_numpy() for h in (0, 1)]
        )
        # H/M realizations independent; columns within model retain their pairing.
        samples -= samples.mean(0)
        for delta, means in [
            ("boundary", [-0.02, 0, 0, 0]),
            ("equal", [0.0, 0.0, 0.0, 0.0]),
            ("gain", [0.02] * 4),
            ("harm", [-0.05, 0, 0, 0]),
        ]:
            n = 600
            M = 4
            x = (
                np.concatenate(
                    [
                        samples[rng.integers(96, size=(n, M, 96)), a : a + 2]
                        for a in (0, 2)
                    ],
                    axis=-1,
                )
                + means
            )
            for rule, den, seq, prefix in [
                ("single12", 1, False, False),
                ("v10_T12", 2 * 6 * (M + 15), False, False),
                ("matched_T12", 2 * 6 * (M + 15), False, False),
                ("family12", M, False, False),
                ("family96", M, False, False),
                ("family_sequential", M, True, False),
                ("ordered_sequence", 1, True, True),
                ("strict_boundary_guard", M, True, False),
            ]:
                verdict = np.zeros((n, M), int)
                used = np.zeros_like(verdict)
                looks = [12, 32, 96] if seq else [96 if rule == "family96" else 12]
                for R in looks:
                    a = x[:, :, :R]
                    avg = a.mean(2)
                    se = a.std(2, ddof=1) / np.sqrt(R)
                    lo = (
                        avg
                        - t.ppf(
                            1
                            - (0.05 if rule == "v10_T12" else 0.025)
                            / (den * len(looks)),
                            R - 1,
                        )
                        * se
                    )
                    hi = avg + t.ppf(1 - 0.025 / (4 * den * len(looks)), R - 1) * se
                    active = verdict == 0
                    used[active] = R
                    accept = (
                        lo.min(-1) > -0.02 + 1e-12
                        if rule == "strict_boundary_guard"
                        else lo.min(-1) >= -0.02 - 1e-12
                    )
                    verdict[active & accept] = 1
                    verdict[active & (hi.min(-1) < -0.02 - 1e-12)] = -1
                passed = verdict == 1
                if prefix:
                    passed = np.logical_and.accumulate(passed, axis=1)
                rows.append(
                    dict(
                        donor=f.stem,
                        donor_k=int(f.stem.split("-k")[-1]),
                        law=delta,
                        rule=rule,
                        simulations=n,
                        candidates=M,
                        p_NI=passed.mean(),
                        p_any=passed.any(1).mean(),
                        p_harm=(verdict == -1).mean(),
                        mean_R=used.mean(),
                    )
                )
    save("power", "simulation", rows)


if __name__ == "__main__":
    for sc in (1, 2, 3):
        for i in range(3):
            for k in (3, 12):
                donor(sc, i, k)
    experiment()
