"""Fit stable cores and return assignments, explanations, profiles and fresh reliability estimates."""

import numpy as np
import pandas as pd
from ensemble import old, data_draw, build_ensemble, outer_seed, chance
from structure12 import evaluate, evaluate_outer, setting, key
from link_study import solutions
from product import explain
from expand import dimension


def fit_stable_links(counts, names, *, keys=None, seed_id=401, archived_mask=None):
    raw = old.validate(counts)
    names = list(names)
    d = raw.shape[1]
    n = len(raw)
    if d not in (4, 14) or len(names) != d or len(set(names)) != d:
        raise ValueError(
            "Provide four or fourteen distinct ballot positions in original order"
        )
    if archived_mask is not None:
        blocks = old.spec(archived_mask)
        if d != 14 or not blocks or any(b < 1 or b >= (1 << d) for b in blocks):
            raise ValueError("Invalid ballot blocks for a Duma nomination")
        covered = 0
        for b in blocks:
            if b & covered:
                raise ValueError("Ballot blocks overlap")
            covered |= b
        if not 0 < dimension(blocks, d) < d - 1:
            raise ValueError("Supply a reduced composition")
    if keys is None:
        keys = pd.DataFrame(
            {"source_line": np.arange(1, n + 1), "uik": np.arange(1, n + 1)}
        )
    keys = keys[["source_line", "uik"]].reset_index(drop=True)
    if len(keys) != n or keys.isna().any().any() or keys.source_line.duplicated().any():
        raise ValueError("Missing or duplicated row identifier")
    canon, _ = old.canonical(raw, names)
    grid, labs = evaluate(canon)
    cfg = key(setting(grid)[0])
    inner = np.array(
        [
            [8121000 + seed_id * 1000 + b + 100000 * h for b in range(4)]
            for h in range(2)
        ]
    )
    ensemble = build_ensemble(raw, names, cfg, inner)
    F, base = solutions(
        raw, dict(y=labs[cfg], members=ensemble, alg=cfg[0], k=cfg[1]), archived_mask
    )
    y, row, core = base["joint"]
    peers = {}
    replays = []
    for h, m in enumerate(("hyper", "multi")):
        peer = []
        for j in range(4, 16):
            raw1 = data_draw(raw, names, outer_seed(seed_id, m, j), m)
            c, _ = old.canonical(raw1, names)
            grid, labs = evaluate_outer(c, cfg) if n > 384 else evaluate(c)
            ident = key(setting(grid)[0])
            seeds = [
                [
                    1300000000 + seed_id * 1000000 + 10000 * h + 100 * j + 10 * v + b
                    for b in range(4)
                ]
                for v in range(2)
            ]
            members = build_ensemble(raw1, names, ident, seeds)
            _, out = solutions(
                raw1,
                dict(y=labs[ident], alg=ident[0], k=ident[1], members=members),
                archived_mask,
            )
            z, r, _ = out["joint"]
            ar, J, _ = chance(y, z, 114500 + j)
            peer.append(J)
            replays.append(
                dict(model=m, rep=j, **r, ari=ar, weak=(J < 0.5).mean(), J=J.mean())
            )
        peers[m] = np.mean(peer, axis=0)
    result = explain(raw, F, y, names, keys, peers, "joint")
    result["assignments"] = result["assignments"].assign(
        core=core["verified"],
        anchor=core["locks"] & ~core["verified"],
        start_group=core["start"] + 1,
        support=core["support"],
    )
    result["groups"] = result["groups"].assign(
        core_size=np.where(core["stable"], core["size"], 0),
        protected_line=keys.source_line.to_numpy()[core["representatives"]],
    )
    result.update(decision=row, replays=pd.DataFrame(replays))
    return result
