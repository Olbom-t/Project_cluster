"""Reproduce the gated pilot. All costly validation is conditional."""

from integrated import (
    OUT,
    IDS,
    PILOT,
    np,
    pd,
    old,
    key,
    setting,
    MODELS,
    draw,
    chance,
    labels,
    archive,
    load,
    robust,
    geometry,
    margins,
    EPS,
    compare,
    Bank,
    LIMIT,
    study,
)
from pilot_tables import summarize
from structure12 import evaluate
from publish_decisions import lower, external_verdict
from closure import audit
import argparse


def fit_full(x, names):
    grid, labs = evaluate(old.canonical(x, names)[0])
    cfg = key(setting(grid)[0])
    return cfg, labs[cfg], pd.DataFrame(grid)


def fixed(x, names, cfg, y, configs, mult, seed):
    # CM's ranks and stopping schedule. Require both raw and chance-corrected peer NI.
    pending = set(configs)
    output = {}
    series = {s: [[], []] for s in pending}
    prev = 0
    for R in (12, 32, 96):
        if not pending:
            break
        for h, m in enumerate(MODELS):
            for j in range(prev, R):
                u = draw(x, names, seed + h * 200 + j, m)
                yy = old.fit(old.exact_matrix(u, old.atom(x.shape[1])), cfg)[0]
                ar0, p0, _ = chance(y, yy, seed + j)
                raw0 = np.nan_to_num(old.overlap(y, yy)[1]).mean()
                for s in pending:
                    z = old.fit(old.exact_matrix(u, s), cfg)[0]
                    ar, p, _ = chance(configs[s], z, seed + j)
                    raw = np.nan_to_num(old.overlap(configs[s], z)[1]).mean()
                    series[s][h].append(
                        (ar - ar0, p.mean() - p0.mean(), raw - raw0, ar)
                    )
        for s in list(pending):
            vals = np.array(series[s])
            verdicts = [old.status(vals[:, :, [0, k]], mult, R)[0] for k in (1, 2)]
            H, M = vals[:, :, 3].mean(1)
            if "harm" in verdicts or "uncertain" not in verdicts or R == 96:
                output[s] = dict(
                    R=R,
                    H=H,
                    M=M,
                    tests=verdicts,
                    ok=all(v == "NI" for v in verdicts) and H >= 0.5 and M > 0,
                )
                pending.remove(s)
        prev = R
    return output


def pick(x, names, cfg, y, mult, seed):
    ls = [y]
    for h, m in enumerate(MODELS):
        for j in range(4):
            u = draw(x, names, seed + 10 * h + j, m)
            ls.append(old.fit(old.exact_matrix(u, old.atom(x.shape[1])), cfg)[0])
    bank = Bank(x, ls)
    # Candidates failing the monotone information test need no clustering here.
    bank.bank = {s: v for s, v in bank.bank.items() if v["diam"] <= LIMIT}
    if not bank.bank:
        return (), y
    F = old.exact_matrix(x, old.atom(x.shape[1]))
    df, good = compare(
        x, y, cfg, F, geometry(F, y), margins(F, y), bank, max(mult, len(bank.bank))
    )
    tests = fixed(x, names, cfg, y, good, max(mult, len(bank.bank)), seed + 100)
    s = choose(df, tests)
    return (s, good[s]) if s else ((), y)


def choose(df, tests):
    valid = df[df["mask"].isin([old.name(s) for s, v in tests.items() if v["ok"]])]
    if valid.empty:
        return ()
    return old.spec(valid.sort_values(["dim", "q", "mask"]).iloc[0]["mask"])


def external(i, x, names, cfg, y, ref, mask=(), z=None, policy=False):
    # Paired full reselection. Never freeze original assignments on new counts.
    records = []
    for h, m in enumerate(MODELS):
        for j in range(16):
            seed = 1912000000 + i * 1000000 + 100000 * h + 1000 * j
            u = draw(x, names, seed, m)
            cfg1, y1, grid = fit_full(u, names)
            F = old.exact_matrix(u, old.atom(u.shape[1]))
            if policy:
                r = robust(grid, cfg1, F, y1, margins(F, y1))
                alt = (r["best_alg"], r["best_k"]) if r["credible"] else cfg1
                s = ()
                z1 = old.fit(F, alt)[0] if alt != cfg1 else y1
            else:
                alt = cfg1
                s, z1 = pick(u, names, cfg1, y1, int(ref.mult), seed + 10)
            ar0, p0, _ = chance(y, y1, seed)
            ar, p, _ = chance(z, z1, seed)
            a = geometry(F, y1)
            b = geometry(F, z1)
            row = dict(
                model=m,
                rep=j,
                seed=seed,
                mask=old.name(s) if s else "FULL",
                reduced=bool(s),
                exact=s == mask,
                ARI=ar,
                delta_ARI=ar - ar0,
                delta_J=p.mean() - p0.mean(),
                gain_Q=a["q"] - b["q"],
                gain_C=b["c10"] - a["c10"],
                baseline_same=cfg == cfg1,
                robust_same=alt == (ref.best_alg, ref.best_k),
                k=alt[1],
                alg=alt[0],
            )
            for v in ("q", "worst", "bigq", "sil", "c10"):
                delta = b[v] - a[v]
                row["slack_" + v] = (
                    delta + 0.02 if v in ("sil", "c10") else EPS(a[v]) - delta
                )
            row["slack_U"] = (
                0.02 + (margins(F, y1) <= 0).mean() - (margins(F, z1) <= 0).mean()
            )
            records.append(row)
    data = pd.DataFrame(records)
    data.to_csv(OUT / str(i) / ("policy.csv" if policy else "fresh.csv"), index=False)
    return data


def decide(i, ref, df):
    result = dict(
        id=i,
        mask="FULL",
        status="полный профиль",
        policy=False,
        alg=ref.alg,
        k=int(ref.k),
    )
    if not (df.prospective.any() or ref.credible):
        return result
    _, x, names, *_ = load(i)
    y = labels(archive(i, "native"))[0]
    cfg = ref.alg, int(ref.k)
    if df.prospective.any():
        masks = [old.spec(s) for s in df.loc[df.prospective, "mask"]]
        configs = {s: old.fit(old.exact_matrix(x, s), cfg)[0] for s in masks}
        tests = fixed(x, names, cfg, y, configs, int(ref.mult), 1882000000 + i * 10000)
        pd.DataFrame([dict(mask=old.name(s), **v) for s, v in tests.items()]).to_csv(
            OUT / str(i) / "internal.csv", index=False
        )
        s = choose(df, tests)
        if s:
            row = df[df["mask"] == old.name(s)].iloc[0].copy()
            row["reduced"] = True
            row["qpath"] = ref.q - row.q >= 0.01 - 1e-12 and row.q_upper < 0
            row["cpath"] = (
                row.c10 - ref.c10 >= 0.05 - 1e-12 and row.q - ref.q <= 0.01 + 1e-12
            )
            out = external(i, x, names, cfg, y, ref, s, configs[s])
            result["status"] = external_verdict(row, out)
            if any(
                g.exact.mean() < 0.75 or lower(g.slack_U) < 0
                for _, g in out.groupby("model")
            ):
                result["status"] = "полный профиль"
            if result["status"] != "полный профиль":
                result["mask"] = old.name(s)
                return result
    if ref.credible:
        z = old.fit(
            old.exact_matrix(x, old.atom(x.shape[1])), (ref.best_alg, int(ref.best_k))
        )[0]
        out = external(i, x, names, cfg, y, ref, z=z, policy=True)
        groups = [g for _, g in out.groupby("model")]
        if (
            all(
                lower(g.delta_ARI) > -0.02
                and lower(g.delta_J) > -0.02
                and g.robust_same.mean() >= g.baseline_same.mean()
                and all(lower(g[v]) >= 0 for v in g if v.startswith("slack_"))
                for g in groups
            )
            and any(
                lower(g.delta_ARI) > 0 and g.delta_ARI.mean() >= 0.02 for g in groups
            )
            and out.robust_same.mean() > out.baseline_same.mean()
        ):
            result.update(policy=True, alg=ref.best_alg, k=int(ref.best_k))
    return result


def main(rebuild):
    decisions = []

    def execute(i):
        d = OUT / str(i)
        if rebuild or not (d / "control.csv").exists():
            study(i)
        row = pd.read_csv(d / "control.csv").iloc[0]
        bank = pd.read_csv(d / "bank.csv", dtype={"mask": str})
        decisions.append(decide(i, row, bank))

    for i in PILOT:
        execute(i)
    if any(v["policy"] or v["mask"] != "FULL" for v in decisions):
        for i in IDS:
            if i not in PILOT:
                execute(i)
    if rebuild or not (OUT / "7/audit.csv").exists():
        audit(7)
    pd.DataFrame(decisions).to_csv(OUT / "decision.csv", index=False)
    summarize([r["id"] for r in decisions])
    print(pd.DataFrame(decisions).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="Recompute pilot from archived counts and memberships",
    )
    main(p.parse_args().rebuild)
