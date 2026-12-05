"""Public entry point. Production labels and budget-constrained alternatives are separate outputs."""

import sys
import numpy as np
import pandas as pd
from dimension_fit import (
    AREA,
    OUT,
    old,
    nominate,
    evaluate,
    setting,
    key,
    measurements,
    load,
    sources,
)
from recommend import analyze
from certification import ga1_test, strict_procedure, historical
from utility import measure_operations, interpret
from structure12 import evaluate_outer
from expand import bank as cm_bank, screen

sys.path.insert(0, str(AREA / "pareto_p1"))
from rule import P1Space


def diagnostics(raw, base, labels, chosen, mult):
    F = old.exact_matrix(raw, old.atom(raw.shape[1]))
    sp = P1Space(F, mult)
    desc = sp.describe(F, base)
    out = []
    for mask in chosen["mask"]:
        if mask == "FULL":
            obs = sp.compare(desc, desc)
        else:
            W = old.exact_matrix(raw, old.spec(mask))
            obs = sp.compare(sp.describe(W, labels[mask]), desc)
        out.append(
            dict(
                mask=mask,
                **{
                    k: obs[k]
                    for k in [
                        "s1_native",
                        "native",
                        "local_bad",
                        "harmed",
                        "severe",
                        "maximum",
                        "concentration",
                        "pairs",
                        "sign",
                        "replicated_lost",
                    ]
                },
            )
        )
    return pd.DataFrame(out).rename(columns={"native": "p1_native"})


def cached(i, raw, names):
    f, x, original, _, _ = load(i)
    if list(names) != list(original) or not np.array_equal(raw, x):
        raise ValueError(
            "Historical measurements require identical votes, feature identifiers and row order"
        )
    folder = OUT / str(i)
    native = pd.read_csv(folder / "native.csv", dtype={"mask": str})
    replays = pd.concat(
        [
            pd.read_csv(folder / f"{m}_{j:02}.csv", dtype={"mask": str})
            for m in ["hyper", "multi"]
            for j in range(16)
        ],
        ignore_index=True,
    )
    with np.load(folder / "labels.npz") as data:
        labels = {s: data[s] for s in native["mask"]}
        np.testing.assert_array_equal(data["source_line"], f.source_line)
    base = native.iloc[0]
    effects, _ = sources(i, (base.alg, int(base.k)))
    mult = len(pd.read_csv(AREA / f"cm1_expanded/results/{i}/coverage.csv"))
    return native, replays, labels, effects, mult


def fit_counts(raw, names, *, archive_id=None, budget=None, seed_id=401):
    raw = old.validate(raw)
    names = list(names)
    d = raw.shape[1]
    if d not in (4, 14) or len(names) != d or len(set(names)) != d:
        raise ValueError("Expected four or fourteen distinct ballot positions")
    if archive_id is not None:
        native, replays, labels, effects, mult = cached(archive_id, raw, names)
    else:
        c, order = old.canonical(raw, names)
        grid, labs = evaluate(c)
        cfg = key(setting(grid)[0])
        base = labs[cfg]
        effects = measure_operations(raw, cfg)
        pool = nominate(raw, effects)
        mult = max(4, len(cm_bank(c, screen(c, base)[0])))
        native, labels = measurements(raw, cfg, pool, labels0=base, strict_mult=mult)
        data = []
        for m in ["hyper", "multi"]:
            for j in range(16):
                x = old.draw(
                    c, 8121000 + seed_id * 1000 + j + 100000 * (m == "multi"), m
                )[:, np.argsort(order)]
                canon, _ = old.canonical(x, names)
                grid, _ = (
                    evaluate_outer(canon, cfg) if len(x) > 384 else evaluate(canon)
                )
                r, _ = measurements(x, key(setting(grid)[0]), pool, labels, j)
                data.append(r.assign(model=m, rep=j))
        replays = pd.concat(data, ignore_index=True)
    candidates, chosen, choice, comparisons = analyze(native, replays)
    production = "FULL"
    certificates = historical(archive_id, native) if archive_id is not None else None
    if certificates is None or certificates.cm12.eq("требует полного перевыбора").any():
        # Include the same historical nominations, if any, in each repeat's pool.
        archive_only = set(native.loc[native.methods.str.contains("archive_"), "mask"])

        def extra(x):
            canon, _ = old.canonical(x, names)
            grid, _ = evaluate(canon)
            pool = nominate(x, measure_operations(x, key(setting(grid)[0])))
            return set(pool) | archive_only

        decision = strict_procedure(
            raw, names, extra, archive_id if archive_id is not None else seed_id
        )
        production = decision["mask"]
        if production != "FULL":
            rr = decision["rows"][production]
            certified_labels = old.fit(
                old.exact_matrix(raw, old.spec(production)), (rr["alg"], int(rr["k"]))
            )[0]
        if certificates is None:
            assessed = set(native["mask"]) - {"FULL"}
            if production != "FULL":
                assessed.add(production)
            certificates = pd.DataFrame(
                [
                    dict(
                        mask=m,
                        **ga1_test(raw, old.spec(m)),
                        cm12=decision["outcome"]
                        if m == production
                        else "без итогового сертификата",
                        native_status=decision["rows"].get(m, {}).get("failures", ""),
                    )
                    for m in sorted(assessed)
                ]
            )
        else:
            pending = certificates.cm12.eq("требует полного перевыбора")
            certificates.loc[pending, "cm12"] = "без итогового сертификата"
            if production != "FULL" and not certificates["mask"].eq(production).any():
                extra_row = dict(
                    mask=production,
                    cm12=decision["outcome"],
                    **ga1_test(raw, old.spec(production)),
                    reason="полный перевыбор",
                )
                certificates = pd.concat(
                    [certificates, pd.DataFrame([extra_row])], ignore_index=True
                )
            certificates.loc[certificates["mask"] == production, "cm12"] = decision[
                "outcome"
            ]
    r = (
        chosen[chosen.practical_default]
        if budget is None
        else chosen[chosen.dim == budget]
    )
    if len(r) != 1:
        raise ValueError(f"Available dimensions: {sorted(chosen.dim)}")
    mask = r.iloc[0]["mask"]
    features, pairs = interpret(effects, names, native.iloc[0].q)
    return dict(
        recommendation=mask,
        labels=labels[mask] + 1,
        production=production,
        production_labels=(labels["FULL"] if production == "FULL" else certified_labels)
        + 1,
        candidates=candidates,
        by_dimension=chosen,
        features=features,
        pairs=pairs,
        comparisons=comparisons,
        certificates=certificates,
        diagnostics=diagnostics(raw, labels["FULL"], labels, chosen, mult),
        replays=replays,
        choice=choice,
    )
