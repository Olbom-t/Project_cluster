"""Reevaluate the frozen bank on whole-file labels, retaining labelwise controls."""

import sys
import pandas as pd
from symmetric_rule import HERE, Space, old
from near_search import Draw, IDS, confirm
from structure12 import evaluate_outer, key, setting
from publish_decisions import external_verdict
from outcomes import chance
import outcomes

OUT = HERE / "results"
BANK = pd.read_csv(HERE / "bank.csv")


def select(dr, bank, original):
    sp = Space(dr.F, dr.mult)
    base = sp.describe(dr.F, dr.y)
    choices = []
    configs = {}
    for s in bank.itertuples():
        mask = s.mask
        spec = dr.local(mask)
        W = old.exact_matrix(dr.c, spec)
        if original:
            ident = (s.alg, s.k)
            z = old.fit(W, ident)[0]
        else:
            grid, labs = evaluate_outer(dr.c, dr.cfg, spec)
            ident = key(setting(grid)[0])
            z = labs[ident]
        cand = sp.describe(W, z)
        ahead = sp.compare(cand, base)
        rev = sp.compare(base, cand)
        assert not (ahead["native"] and rev["native"])
        if original:
            assert abs(ahead["q"] - s.archived_q) < 1e-10
        choices.append(
            dict(
                id=dr.i,
                tag=dr.tag,
                mask=mask,
                dim=s.dim,
                alg=ident[0],
                k=ident[1],
                methods=s.methods,
                **ahead,
                reverse_native=rev["native"],
                reverse_failed=rev["failed"],
                previous_failures=s.previous_failures,
                source_line=dr.f.source_line.iloc[ahead["line_index"]],
                self_preferred=sp.compare(cand, cand)["native"],
            )
        )
        if ahead["native"]:
            configs[spec] = (ident, z)
    paired = confirm(dr.c, dr.cfg, dr.y, configs, dr.mult) if configs else {}
    for row in choices:
        s = dr.local(row["mask"])
        row["inner"] = False
        if s in paired:
            row.update(paired[s])
            row["inner"] = bool(paired[s]["accepted"])
    rows = pd.DataFrame(choices)
    valid = rows[rows.inner].sort_values(["dim", "q", "mask"])
    return rows, (valid.iloc[0] if len(valid) else None), base, configs


def run(i):
    path = OUT / str(i)
    path.mkdir(exist_ok=True, parents=True)
    b = BANK[BANK.id.eq(i)]
    dr = Draw(i, "native")
    rows, winner, base, configs = select(dr, b, True)
    rows.to_csv(path / "native.csv", index=False)
    if winner is None:
        return
    references = {
        r["mask"]: z
        for r in rows[rows.inner].to_dict("records")
        for _, z in [configs[dr.local(r["mask"])]]
    }
    draws = []
    outcomes.OUT = OUT / "history_cache"
    for m in ["hyper", "multi"]:
        for j in range(16):
            tag = f"{m}_{j:02}"
            d = Draw(i, tag)
            trial, w, base_repeat, zs = select(d, b, False)
            trial.to_csv(path / (tag + ".csv"), index=False)
            reduced = w is not None
            z = zs[d.local(w["mask"])][1] if reduced else d.y
            ab, pb, _ = chance(dr.y, d.y, 91000 + j)
            for s, y in references.items():
                ar, p, _ = chance(y, z, 91000 + j)
                r = dict(
                    mask=s,
                    model=m,
                    rep=j,
                    reduced=reduced,
                    selected=w["mask"] if reduced else d.base["mask"],
                    ARI=ar,
                    delta_ARI=ar - ab,
                    delta_J=p.mean() - pb.mean(),
                    gain_Q=w.gain_Q if reduced else 0.0,
                    gain_C=w.gain_C if reduced else 0.0,
                )
                for k, field in [
                    ("q", "q"),
                    ("sil", "sil"),
                    ("c10", "c10"),
                    ("worst", "worst_q"),
                    ("bigq", "bigq"),
                ]:
                    v = base_repeat["g"][k]
                    val = w[field] if reduced else v
                    r["slack_" + k] = (
                        val - v + 0.02
                        if k in ("sil", "c10")
                        else min(old.v.eps(v), old.v.eps(val)) - (val - v)
                    )
                draws.append(r)
    external = pd.DataFrame(draws)
    external.to_csv(path / "full_repeats.csv", index=False)
    decisions = []
    for _, r in rows[rows.inner].iterrows():
        a = r.copy()
        a["reduced"] = True
        group = external[external["mask"] == r["mask"]]
        decisions.append(
            dict(
                mask=r["mask"],
                improving=external_verdict(a, group) == "улучшающее сокращение",
                same=int((group.selected == r["mask"]).sum()),
            )
        )
    pd.DataFrame(decisions).to_csv(path / "external.csv", index=False)


if __name__ == "__main__":
    for i in list(map(int, sys.argv[1:])) or IDS:
        run(i)
