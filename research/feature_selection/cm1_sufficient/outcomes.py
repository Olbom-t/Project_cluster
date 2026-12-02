"""CM1.2-D composes the frozen CM1.1-D stage with independent decision gates."""

from pathlib import Path
import sys
from unittest.mock import patch
from functools import cached_property
from concurrent.futures import ProcessPoolExecutor
from shutil import copyfile

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "cm1_expanded"))
import study_cm as ext
from expand import bank, simple, screen, assignments, witness, family_size
from study_cm import (
    old,
    np,
    pd,
    cm,
    margins,
    dimension,
    confirm,
    chance,
    evaluate,
    evaluate_outer,
    setting,
    key,
)
from scipy.stats import t

OUT = HERE / "results"
METHODS = ("CM1.2-D", "12.0-D B", "GA1", "mass", "variance")
IDS = tuple(cm.IDS)
CONTROL = 201


def read(p):
    return pd.read_csv(p, dtype={"mask": str, "s": str})


def tag_parts(tag):
    if tag == "native":
        return None, 0
    m, j = tag.split("_")
    return m, int(j)


def historic(i, tag):
    path = ext.OUT / str(i) / (tag + ".csv")
    if not path.exists():
        cache = OUT / "stage"
        folder = cache / str(i)
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "labels.csv").exists():
            copyfile(ext.OUT / str(i) / "labels.csv", folder / "labels.csv")
        with patch.object(ext, "OUT", cache):
            ext.run((i, *tag_parts(tag)))
        path = folder / (tag + ".csv")
    return read(path)


def shape_checks(r, base, upper):
    return {
        k: bool(v)
        for k, v in {
            "cover_NI": r.c10 >= base.c10 - 0.02 - 1e-12,
            "silhouette": r.sil >= base.sil - 0.02 - 1e-12,
            "Q_bound": upper <= old.v.eps(base.q) + 1e-12,
            "largest": r.bigq <= base.bigq + old.v.eps(base.bigq) + 1e-12,
            "worst": r.worst <= base.worst + old.v.eps(base.worst) + 1e-12,
        }.items()
    }


class Draw:
    def __init__(self, i, tag):
        self.i, self.tag = i, tag
        self.f, raw, self.names, _ = ext.data(i)
        self.d = len(self.names)
        c, p = old.canonical(raw, self.names)
        self.model, j = tag_parts(tag)
        if self.model:
            x = old.draw(
                c, 8121000 + i * 1000 + j + 100000 * (self.model == "multi"), self.model
            )[:, np.argsort(p)]
            c, p = old.canonical(x, self.names)
        self.c, self.order = c, p
        self.tab = historic(i, tag)
        self.base = self.tab[self.tab.test == "baseline"].iloc[0].copy()
        self.cfg = (self.base.alg, int(self.base.k))
        self.bits = old.atom(self.d)
        self.rows = {}
        self.labels = {}
        self.pending = {}
        self.candidates = self.tab[self.tab.test != "baseline"]
        self.conditional = (
            read(ext.OUT / "conditional.csv")
            .query("id==@i and tag==@tag")
            .set_index("mask")
        )
        self.known = {}
        if i in IDS:
            filename = f"{i:02}{'_' + tag if self.model else ''}.csv"
            archive = cm.real_dir(i)
            if (archive / "B_candidates" / filename).exists():
                self.btab = read(archive / "B_candidates" / filename)
                self.btab = self.btab[self.btab["mode"] == "adaptive"]
                self.known = {r.s: (r.alg, int(r.k)) for r in self.btab.itertuples()}
            elif (archive / "B_bounds" / filename).exists():
                # This old early exit used absolute C10; only reuse the nominee list.
                self.btab = read(archive / "B_bounds" / filename)
            else:
                from features12 import candidates

                nominees, _ = candidates(self.c, dict(alg=self.cfg[0], k=self.cfg[1]))
                self.btab = pd.DataFrame(
                    {"s": [old.name(old.remap(s, self.order)) for s in nominees]}
                )
            prev = cm.OUT / str(i) / (tag + ".csv")
            if prev.exists():
                for _, r in read(prev).dropna(subset=["alg"]).iterrows():
                    self.known[r["mask"]] = (r.alg, int(r.k))
        self.known.update(
            {r["mask"]: (r.alg, int(r.k)) for _, r in self.tab.iterrows()}
        )

    @cached_property
    def F(self):
        return old.exact_matrix(self.c, self.bits)

    @cached_property
    def y(self):
        if self.tag == "native":
            return read(ext.OUT / str(self.i) / "labels.csv").full.to_numpy() - 1
        return old.fit(self.F, self.cfg)[0]

    @cached_property
    def geometry(self):
        pairs = old.order_matrix(self.F)
        g = old.geometry(pairs, self.y, self.cfg[1], True)
        assert np.isclose(g["q"], self.base.q, atol=1e-12)
        return pairs, g

    @cached_property
    def core_margin(self):
        return margins(self.F, self.y)

    @cached_property
    def mult(self):
        if self.d == 4:
            return family_size(4)
        if self.tag == "native":
            return len(read(ext.OUT / str(self.i) / "coverage.csv"))
        return len(bank(self.c, screen(self.c, self.y)[0]))

    def local(self, mask):
        return old.backmap(old.spec(mask), self.order)

    def proposals(self, method):
        if method == "CM1.2-D":
            return list(self.candidates["mask"])
        if method == "12.0-D B":
            return list(dict.fromkeys(self.btab.s))
        if method == "GA1":
            if self.model:
                archived = read(AREA / "exhaustive_a/replays.csv")
                _, j = tag_parts(self.tag)
                r = archived[
                    (archived.id == self.i)
                    & (archived.model == self.model)
                    & (archived.rep == j)
                ].iloc[0]
            else:
                r = (
                    read(AREA / "exhaustive_a/comparison.csv")
                    .set_index("id")
                    .loc[self.i]
                )
            if int(r.TV) == 0:
                return []
            from solver import exact_search

            return [
                old.name(old.remap(s, self.order))
                for s, (ok, *_) in exact_search(self.c).items()
                if ok
                and 0 < dimension(s, self.d) < self.d - 1
                and old.reconstruct(self.c, s) <= 0.02 + 1e-14
            ]
        return [old.name(old.remap(simple(self.c)[method], self.order))]

    def reduced_labels(self, mask):
        if mask not in self.labels:
            row = self.rows[mask]
            self.labels[mask] = old.fit(
                old.exact_matrix(self.c, self.local(mask)), (row["alg"], int(row["k"]))
            )[0]
        return self.labels[mask]

    def assess(self, mask):
        if mask in self.rows:
            return
        s = self.local(mask)
        candidates = self.candidates[self.candidates["mask"] == mask]
        if len(candidates):
            row = candidates.iloc[0].to_dict()
            failures = set(str(row["failed"]).split(",")) - {"nan", "", "quality_path"}
            row["failures"] = ",".join(sorted(failures))
            row["origin"] = "CM1.1-D"
            if failures:
                row["accepted"] = False
            elif row.get("failed") == "quality_path":
                if mask in self.conditional.index:
                    row.update(self.conditional.loc[mask].to_dict())
                    row["origin"] = "archived paired NI"
                else:
                    self.pending[mask] = True
            self.rows[mask] = row
            return
        row = dict(
            mask=mask,
            dim=dimension(s, self.d),
            accepted=False,
            test="shape",
            origin="common assessment",
        )
        self.rows[mask] = row
        W = old.exact_matrix(self.c, s)
        a, b = witness(self.F, W, self.y, self.core_margin > 0.02 + 1e-12)
        if a >= 0:
            row.update(
                failures="protected_pair",
                line_i=self.f.source_line.iloc[a],
                line_j=self.f.source_line.iloc[b],
            )
            return
        if mask in self.known:
            ident = self.known[mask]
            z = old.fit(W, ident)[0]
            rr = old.geometry(self.geometry[0], z, ident[1], True)
            rr["sil"] = old.silhouette(self.F, z, ident[1])
        else:
            grid, labs = (
                evaluate_outer(self.c, self.cfg, s)
                if len(self.c) > 384
                else evaluate(self.c, s)
            )
            rr = setting(grid)[0]
            ident = key(rr)
            z = labs[ident]
        base = self.base.copy()
        for k in ("bigq", "worst"):
            base[k] = self.geometry[1][k]
        upper = (
            rr["q"]
            - base.q
            + t.ppf(1 - 0.05 / self.mult, 7)
            * np.sqrt(7)
            * np.std(rr["jq"] - self.geometry[1]["jq"])
        )
        checks = shape_checks(pd.Series(rr), base, upper)
        bad, repaired = assignments(self.F, W, self.y, z, self.core_margin)
        checks["individual"] = bad == len(repaired)
        row.update(
            alg=ident[0],
            k=ident[1],
            **{k: rr[k] for k in ("q", "c10", "sil", "bigq", "worst")},
            upper=upper,
            old_bad=bad,
            rescued=len(repaired),
            absolute=rr["c10"] >= 0.90 - 1e-12,
            qpath=base.q - rr["q"] >= 0.01 - 1e-12 and upper < 0,
            cpath=rr["c10"] - base.c10 >= 0.05 - 1e-12
            and rr["q"] - base.q <= 0.01 + 1e-12,
            failures=",".join(k for k, v in checks.items() if not v),
        )
        if all(checks.values()):
            self.pending[mask] = True
            self.labels[mask] = z

    def evaluate_methods(self, methods):
        pools = {m: self.proposals(m) for m in methods}
        for mask in sorted(set().union(*pools.values())):
            self.assess(mask)
        configs = {}
        for mask in self.pending:
            r = self.rows[mask]
            configs[self.local(mask)] = (
                (r["alg"], int(r["k"])),
                self.reduced_labels(mask),
            )
        if configs:
            for s, r in confirm(self.c, self.cfg, self.y, configs, self.mult).items():
                mask = old.name(old.remap(s, self.order))
                self.rows[mask].update(r)
        return pools


def run(job):
    i, tag, methods = job
    path = OUT / str(i)
    path.mkdir(parents=True, exist_ok=True)
    dest = path / (tag + ".csv")
    if dest.exists() and (
        tag == "native" or read(dest).filter(like="slack_").notna().all().all()
    ):
        return
    dr = Draw(i, tag)
    pools = dr.evaluate_methods(methods)
    results = []
    checked = []
    for mask, row in dr.rows.items():
        checked.append(
            dict(**row, methods="|".join(m for m, p in pools.items() if mask in p))
        )
    pd.DataFrame(
        checked,
        columns=None if checked else ["mask", "methods", "accepted", "failures"],
    ).to_csv(path / (tag + "_masks.csv"), index=False)
    native_labels = dr.f.copy() if tag == "native" else read(path / "labels.csv")
    for method, p in pools.items():
        valid = [mask for mask in p if dr.rows[mask]["accepted"]]
        mask = (
            min(valid, key=lambda s: (dr.rows[s]["dim"], dr.rows[s]["q"], dr.local(s)))
            if valid
            else dr.base["mask"]
        )
        base = dr.base
        r = dr.rows[mask] if valid else base
        row = dict(
            file=i,
            tag=tag,
            method=method,
            mask=mask,
            dim=r["dim"],
            q=r["q"],
            c10=r["c10"],
            sil=r["sil"],
            alg=r["alg"],
            k=r["k"],
            reduced=bool(valid),
            alternatives="|".join(sorted(valid)),
            n_alt=len(valid),
            proposed=len(p),
            absolute=r["c10"] >= 0.90 - 1e-12,
            qpath=bool(valid and r["qpath"]),
            cpath=bool(valid and r["cpath"]),
            gain_Q=base.q - r["q"],
            gain_C=r["c10"] - base.c10,
        )
        if tag == "native":
            native_labels[method] = (dr.reduced_labels(mask) if valid else dr.y) + 1
        else:
            orig = native_labels[method].to_numpy() - 1
            base_orig = read(ext.OUT / str(i) / "labels.csv").full.to_numpy() - 1
            # Reuse an archived paired stability score only when both partitions match.
            cached = dr.tab[dr.tab.chosen].iloc[0]
            ab, pb = cached.base_ARI, cached.base_J
            if not valid and np.array_equal(orig, base_orig):
                ar, peer = ab, pb
            else:
                _, j = tag_parts(tag)
                ar, pe, _ = chance(
                    orig, dr.reduced_labels(mask) if valid else dr.y, 91000 + j
                )
                peer = pe.mean()
            row.update(ARI=ar, J=peer, delta_ARI=ar - ab, delta_J=peer - pb)
            for k in ("q", "c10", "sil", "bigq", "worst"):
                v = base.get(k, np.nan)
                if pd.isna(v):
                    v = dr.geometry[1][k]
                value = r[k] if valid else v
                row["slack_" + k] = (
                    (value - v + 0.02)
                    if k in ("c10", "sil")
                    else old.v.eps(v) - (value - v)
                )
        results.append(row)
    if tag == "native":
        native_labels.to_csv(path / "labels.csv", index=False)
    pd.DataFrame(results).to_csv(dest, index=False)


if __name__ == "__main__":
    jobs = []
    for i in (*IDS, CONTROL):
        methods = METHODS if i in IDS else METHODS[:1]
        if sys.argv[1] == "native":
            jobs.append((i, "native", methods))
            continue
        n = read(OUT / str(i) / "native.csv").set_index("method")
        for j in range(16):
            selected = [m for m in methods if j < 2 or n.loc[m, "reduced"]]
            if selected:
                jobs.extend((i, f"{h}_{j:02}", selected) for h in ("hyper", "multi"))
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, jobs, chunksize=1))
