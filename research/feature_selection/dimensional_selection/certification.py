"""Delegate strict admission to frozen GA1 and CM1.2-D, independently of descriptive ranks."""

import numpy as np
import pandas as pd
from dimension_fit import old, AREA
from outcomes import Draw, confirm, chance
from expand import screen, search
from solver import compare
from publish_decisions import external_verdict
from structure12 import evaluate, evaluate_outer, setting, key


def ga1_test(raw, s):
    # The same integer comparison as GA1, restricted to the requested point.
    c = old.validate(raw)
    tot = c.sum(1)
    d = c.shape[1]
    if 2 * int(tot.max()) ** 4 > np.iinfo(np.int64).max:
        raise ValueError("GA1 integer range exceeded")
    mapping = np.full(d, -1, np.int64)
    bins = 0
    for block in s:
        if block.bit_count() == 1:
            mapping[block.bit_length() - 1] = -2
        else:
            for j in range(d):
                if block >> j & 1:
                    mapping[j] = bins
            bins += 1
    ok, *_ = compare(c, tot, np.arange(len(c)), mapping, bins)
    rec = old.reconstruct(c, s) if ok else np.nan
    return dict(
        tv_ok=bool(ok), reconstruction=rec, ga1=bool(ok and rec <= 0.02 + 1e-14)
    )


class StrictInput(Draw):
    """Supply in-memory votes to the existing native tests; no new thresholds."""

    def __init__(self, raw, names, extra, base_cfg=None):
        self.c, self.order = old.canonical(raw, names)
        self.d = len(names)
        self.bits = old.atom(self.d)
        grid, labs = (
            evaluate_outer(self.c, base_cfg)
            if base_cfg and len(raw) > 384
            else evaluate(self.c)
        )
        r = setting(grid)[0]
        self.cfg = key(r)
        self.y = labs[self.cfg]
        self.base = pd.Series(r)
        self.f = pd.DataFrame({"source_line": np.arange(len(raw)) + 1})
        self.rows = {}
        self.pending = {}
        self.labels = {}
        self.known = {}
        self.candidates = pd.DataFrame(columns=["mask"])
        prior = screen(self.c, self.y)[0]
        log, nom = search(
            self.c, self.F, self.y, self.core_margin > 0.02 + 1e-12, prior
        )
        self.mult = max(4, len(log))
        self.pool = {old.name(old.remap(s, self.order)) for s in nom} | set(extra)

    def proposals(self, method):
        return sorted(self.pool)

    def pick(self):
        self.evaluate_methods(["CM1.2-D"])
        yes = [m for m, r in self.rows.items() if r["accepted"]]
        if not yes:
            return None, self.y
        mask = min(
            yes, key=lambda m: (self.rows[m]["dim"], self.rows[m]["q"], self.local(m))
        )
        return mask, self.reduced_labels(mask)


def strict_procedure(raw, names, extra_builder, seed_id):
    orig = StrictInput(raw, names, extra_builder(raw))
    mask, z = orig.pick()
    if mask is None:
        return dict(outcome="полный профиль", mask="FULL", rows=orig.rows, external=[])
    w = pd.Series(orig.rows[mask])
    w["reduced"] = True
    rows = []
    for model in ["hyper", "multi"]:
        for j in range(16):
            c = old.draw(
                orig.c,
                8121000 + seed_id * 1000 + j + 100000 * (model == "multi"),
                model,
            )[:, np.argsort(orig.order)]
            dr = StrictInput(c, names, extra_builder(c), orig.cfg)
            m, y = dr.pick()
            g = dr.geometry[1]
            obs = dr.rows[m] if m else {**g, "sil": dr.base.sil}
            ar, p, _ = chance(z, y, 91000 + j)
            a, b, _ = chance(orig.y, dr.y, 91000 + j)
            r = dict(
                model=model,
                reduced=bool(m),
                ARI=ar,
                delta_ARI=ar - a,
                delta_J=p.mean() - b.mean(),
                gain_Q=g["q"] - obs["q"],
                gain_C=obs["c10"] - g["c10"],
            )
            for k in ["q", "c10", "sil", "bigq", "worst"]:
                base = dr.base.sil if k == "sil" else g[k]
                diff = obs[k] - base
                r["slack_" + k] = (
                    diff + 0.02 if k in ["sil", "c10"] else old.v.eps(base) - diff
                )
            rows.append(r)
    outcome = external_verdict(w, pd.DataFrame(rows))
    return dict(
        outcome=outcome,
        mask=mask if outcome != "полный профиль" else "FULL",
        rows=orig.rows,
        external=rows,
    )


def historical(i, native):
    """Reuse exact whole-family proofs; invoke the original adaptive assessor where needed."""
    summary = (
        pd.read_csv(AREA / "cm1_sufficient/tables/Сводка.csv").set_index("file").loc[i]
    )
    ga = pd.read_csv(AREA / "exhaustive_a/summary.csv").set_index("id").loc[i]
    mixed = pd.read_csv(AREA / "cm1_mixed/results/summary.csv").set_index("id")
    assert ga.A == 0 and ga.TV == 0
    facts = []
    for path, idkey in [
        ("cm1_sufficient/tables/Допуск составов.csv", "file"),
        ("cm1_search/results/native_fits.csv", "id"),
        ("cm1_near/results/fits.csv", "id"),
    ]:
        table = pd.read_csv(AREA / path)
        for _, r in table[table[idkey] == i].iterrows():
            if pd.notna(r.get("failures")) and str(r.failures) not in ("nan", ""):
                facts.append((r["mask"], r.failures))
    reasons = dict(facts)
    pending = []
    out = []
    for r in native[native["mask"] != "FULL"].itertuples():
        why = ""
        if "pair" in str(r.cm_failures).split(","):
            why = "защищённая пара"
        elif i in mixed.index and r.dim == 12 and mixed.loc[i, "open"] == 0:
            why = "полный архивный охват размерности 12"
        elif r.mask in reasons:
            why = reasons[r.mask]
        elif summary.complete and not summary.unresolved_NI:
            why = "полный архивный охват"
        row = dict(
            id=i,
            mask=r.mask,
            dim=r.dim,
            ga1=False,
            cm12="отказ" if why else "ожидает проверки",
            reason=why,
        )
        out.append(row)
        if not why:
            pending.append(row)
    if pending:
        dr = Draw(i, "native")
        for r in pending:
            dr.assess(r["mask"])
        cfg = {
            dr.local(m): (
                (dr.rows[m]["alg"], int(dr.rows[m]["k"])),
                dr.reduced_labels(m),
            )
            for m in dr.pending
        }
        for s, e in confirm(dr.c, dr.cfg, dr.y, cfg, dr.mult).items():
            dr.rows[old.name(old.remap(s, dr.order))].update(e)
        for r in pending:
            ev = dr.rows[r["mask"]]
            if ev.get("accepted"):
                r.update(cm12="требует полного перевыбора", reason="внутренний NI")
            elif ev.get("test") == "uncertain":
                r.update(cm12="неопределённость", reason="парный NI")
            else:
                r.update(cm12="отказ", reason=ev.get("failures") or ev.get("test"))
    return pd.DataFrame(out)
