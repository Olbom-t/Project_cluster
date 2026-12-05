"""Interpret measured delete-one/delete-two contrasts, with an engine for new ballots."""

from itertools import combinations
import numpy as np
import pandas as pd
from dimension_fit import old, geometry, order_features


def measure_operations(raw, cfg):
    """Fallback when compatible full-file, fixed-structure effects are unavailable."""
    d = raw.shape[1]
    atoms = old.atom(d)
    F = old.exact_matrix(raw, atoms)
    y = old.fit(F, cfg)[0]
    g = geometry(F, y)
    rows = []
    singles = {}

    def add(s, tag, indices):
        z = old.fit(old.exact_matrix(raw, s), cfg)[0]
        v = geometry(F, z)
        r = dict(
            s=old.name(s),
            operation=tag,
            delta_Q=v["q"] - g["q"],
            delta_C=v["c10"] - g["c10"],
            delta_sil=v["sil"] - g["sil"],
            ARI_base=old.overlap(y, z)[0],
        )
        if tag == "omit_pair":
            for field in ["delta_Q", "delta_C", "delta_sil"]:
                r["interaction_" + field] = r[field] - sum(
                    singles[h][field] for h in indices
                )
        rows.append(r)
        return r

    for j in range(d):
        singles[j] = add(tuple(x for x in atoms if x != 1 << j), "omit_one", [j])
    p = raw / raw.sum(1, keepdims=True)
    for j, h in combinations(
        sorted(map(int, np.argsort(p.mean(0), kind="stable")[:4])), 2
    ):
        rem = tuple(x for x in atoms if x not in (1 << j, 1 << h))
        add(rem, "omit_pair", [j, h])
        add(tuple(sorted((*rem, (1 << j) | (1 << h)))), "merge_pair", [j, h])
    return pd.DataFrame(rows)


def interpret(tab, names, base_q):
    d = len(names)
    allbits = (1 << d) - 1
    eps = old.v.eps(base_q)
    cut = np.array([eps, 0.02, 0.02])
    cols = ["delta_Q", "delta_C", "delta_sil"]
    single = {}
    out = []
    pairs = []
    order = order_features(tab, d)
    for a in tab[tab.operation == "omit_one"].to_dict("records"):
        j = (allbits ^ sum(old.spec(a["s"]))).bit_length() - 1
        harm = np.array([a["delta_Q"], -a["delta_C"], -a["delta_sil"]])
        weak = bool(np.all(abs(harm) <= cut + 1e-12))
        role = (
            "информативен по "
            + ",".join(np.array(["Q95", "C10", "силуэту"])[harm > cut + 1e-12])
            if (harm > cut + 1e-12).any()
            else (
                "кандидат на избыточность по форме"
                if weak
                else "удаление улучшает отдельные метрики"
            )
        )
        single[j] = (harm, weak)
        out.append(
            dict(
                position=j + 1,
                name=names[j],
                priority=order.index(j) + 1,
                role=role,
                **{v: a[v] for v in [*cols, "ARI_base"]},
            )
        )
    mergers = {}
    for a in tab[tab.operation == "merge_pair"].to_dict("records"):
        m = [x for x in old.spec(a["s"]) if x.bit_count() == 2][0]
        mergers[m] = a
    for a in tab[tab.operation == "omit_pair"].to_dict("records"):
        mask = allbits ^ sum(old.spec(a["s"]))
        j, h = [n for n in range(d) if mask >> n & 1]
        loss = np.array([a["delta_Q"], -a["delta_C"], -a["delta_sil"]])
        interaction = loss - single[j][0] - single[h][0]
        harm = bool((loss > cut + 1e-12).any())
        interchangeable = bool(single[j][1] and single[h][1] and harm)
        m = mergers.get(mask, {})
        pairs.append(
            dict(
                j=j + 1,
                h=h + 1,
                name_j=names[j],
                name_h=names[h],
                joint_harm=harm,
                interchangeable=interchangeable,
                excess_harm=bool(
                    ((interaction > cut + 1e-12) & (loss > cut + 1e-12)).any()
                ),
                I_Q=interaction[0],
                I_C=-interaction[1],
                I_sil=-interaction[2],
                merge_Q=m.get("delta_Q"),
                merge_C=m.get("delta_C"),
                merge_sil=m.get("delta_sil"),
                **{v: a[v] for v in [*cols, "ARI_base"]},
            )
        )
    return pd.DataFrame(out), pd.DataFrame(pairs)
