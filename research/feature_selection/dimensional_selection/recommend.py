"""Empirical minimax ranks. The last 12 paired streams do not select primary winners."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t
from dimension_fit import CRITERIA


def rank_points(frame, criteria):
    out = frame.copy().reset_index(drop=True)
    ranks = []
    for col, direction in criteria.items():
        rank = rankdata(
            np.round(out[col].to_numpy(dtype=float) * direction, 12), method="min"
        ).astype(int)
        ranks.append(rank)
    vectors = np.stack(ranks, axis=1)
    out["rank_vector"] = ["/".join(map(str, sorted(v, reverse=True))) for v in vectors]
    keys = [
        (
            tuple(sorted(v, reverse=True)),
            tuple(map(int, m.split("."))) if m != "FULL" else (),
        )
        for v, m in zip(vectors, out["mask"])
    ]
    best = min(range(len(out)), key=keys.__getitem__)
    out["winner"] = np.arange(len(out)) == best
    return out


def select(df):
    curves = pd.concat(
        [rank_points(g, CRITERIA) for _, g in df.groupby("dim")], ignore_index=True
    )
    budgets = curves[curves.winner]
    decision = rank_points(budgets, {**CRITERIA, "dim": 1})
    return curves, decision


def dimensions(native, replay):
    m = replay.groupby(["mask", "model"]).ari.mean().unstack()
    out = native.copy().set_index("mask")
    out["H"] = m.hyper
    out["M"] = m.multi
    out["stability"] = m.min(axis=1)
    return out.reset_index()


def reselect(draws):
    g = draws.groupby(["mask", "dim", "methods"], as_index=False)[
        list(CRITERIA)[:-1]
    ].mean()
    return select(dimensions(g, draws))


def analyze(native, replays):
    learn = replays[replays.rep < 4]
    hold = replays[replays.rep >= 4]
    candidates, choice = select(dimensions(native, learn))
    best = choice[choice.winner].iloc[0]["mask"]
    chosen = candidates[candidates.winner].copy()
    va, vd = reselect(hold)
    agree = {s: 0 for s in chosen["mask"]}
    overall = 0
    for _, pair in hold.groupby("rep"):
        ca, de = reselect(pair)
        for mask in ca[ca.winner]["mask"]:
            if mask in agree:
                agree[mask] += 1
        overall += int(de[de.winner].iloc[0]["mask"] == best)
    chosen["holdout_count"] = chosen["mask"].map(agree)
    chosen["holdout_winner"] = chosen["mask"].isin(set(va[va.winner]["mask"]))
    chosen["practical_default"] = chosen["mask"] == best
    chosen["default_count"] = np.where(chosen.practical_default, overall, np.nan)
    chosen["holdout_default"] = chosen["mask"] == vd[vd.winner].iloc[0]["mask"]
    means = hold.groupby(["mask", "model"])[
        ["q", "c10", "sil", "unjustified", "loss", "ari", "J", "weak"]
    ].mean()
    for model in ["hyper", "multi"]:
        for metric in means.columns:
            chosen["validation_" + model + "_" + metric] = chosen["mask"].map(
                means.xs(model, level="model")[metric]
            )
    comparisons = []
    for w in chosen.itertuples():
        if w.mask == "FULL":
            continue
        targets = {"full": "FULL"}
        for method in ["mass", "variance"]:
            targets[method] = candidates[
                (candidates.dim == w.dim)
                & candidates.methods.str.split("|", regex=False).map(
                    lambda items: method in items
                )
            ].iloc[0]["mask"]
        for target, other in targets.items():
            for model, part in hold.groupby("model"):
                a = part[part["mask"] == w.mask].set_index("rep")
                b = part[part["mask"] == other].set_index("rep")
                for k in means.columns:
                    diff = a[k] - b[k]
                    assert len(diff) == 12 and diff.notna().all()
                    half = t.ppf(0.975, 11) * diff.std(ddof=1) / np.sqrt(12)
                    comparisons.append(
                        dict(
                            dim=w.dim,
                            mask=w.mask,
                            against=target,
                            other=other,
                            model=model,
                            metric=k,
                            delta=diff.mean(),
                            lower=diff.mean() - half,
                            upper=diff.mean() + half,
                        )
                    )
    return candidates, chosen, choice, pd.DataFrame(comparisons)
