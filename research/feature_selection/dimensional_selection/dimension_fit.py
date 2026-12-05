"""Finite dimension-wise search, archive adapters and common-k quantitative comparison."""

from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "full_profile_final"))
from compare_full import old, load, real_dir, chance, margins, geometry, IDS
from outcomes import shape_checks
from expand import assignments, witness, dimension
from structure12 import evaluate, setting, key
from numba import njit
from fast_tv import compact_geometry

OUT = HERE / "results"
CRITERIA = {"q": 1, "c10": -1, "sil": -1, "unjustified": 1, "loss": 1, "stability": -1}


def leximin(df, criteria, identifier="mask"):
    ranks = np.array(
        [
            rankdata(
                np.round(df[c].to_numpy(dtype=float) * direction, 12), method="min"
            )
            for c, direction in criteria.items()
        ]
    ).T
    return min(
        range(len(df)),
        key=lambda i: (tuple(sorted(ranks[i], reverse=True)), df.iloc[i][identifier]),
    )


def order_features(effects, d):
    singles = effects.query("operation=='omit_one'").copy()
    singles["position"] = [
        (((1 << d) - 1) ^ sum(old.spec(s))).bit_length() for s in singles.s
    ]
    assert set(singles.position) == set(range(1, d + 1))
    ranks = np.stack(
        [
            rankdata(dir * singles[c].round(12), method="min")
            for c, dir in [("delta_Q", -1), ("delta_C", 1), ("delta_sil", 1)]
        ],
        axis=1,
    )
    return [
        int(singles.position.iloc[i]) - 1
        for i in sorted(
            range(d),
            key=lambda j: (
                tuple(sorted(ranks[j], reverse=True)),
                singles.position.iloc[j],
            ),
        )
    ]


def nominate(raw, effects, archive=None):
    n, d = raw.shape
    p = raw / raw.sum(1, keepdims=True)
    order = order_features(effects, d)
    ranks = {
        "mass": np.argsort(-p.mean(0), kind="stable"),
        "variance": np.argsort(-p.var(0), kind="stable"),
        "utility": order,
    }
    pairs = effects.query(
        "operation=='omit_pair' and interaction_delta_Q>0"
    ).sort_values(["interaction_delta_Q", "s"], ascending=[False, True])
    proposals = {}

    def add(s, tag):
        spec = tuple(sorted(map(int, s)))
        proposals.setdefault(old.name(spec), []).append(tag)

    for r in budgets(d):
        for method, ranking in ranks.items():
            add([1 << int(j) for j in ranking[:r]], method)
        keep = [1 << j for j in order[:r]]
        add(keep + [((1 << d) - 1) ^ sum(keep)], "utility_aggregate")
        if r >= 2:
            for mask in pairs.s:
                pair = [j for j in order if not (sum(old.spec(mask)) & (1 << j))]
                if all(j not in order[:r] for j in pair):
                    add(keep[:-1] + [1 << pair[0]], "joint_utility")
                    break
        if archive is not None:
            a = archive[archive.dim == r]
            for metric in ["q", "bad"]:
                t = a.dropna(subset=[metric]).sort_values(["mismatch", metric, "mask"])
                if len(t):
                    add(old.spec(t.iloc[0]["mask"]), "archive_" + metric)
    return proposals


def budgets(d):
    return (
        [1, 2]
        if d == 4
        else sorted({r for r in (3, 6, 9, 12) if r < d - 1}) or list(range(1, d - 1))
    )


def sources(i, cfg):
    prior = pd.read_csv(
        AREA / "local_feature_tv/tables/Прежние эффекты на всех УИК.csv"
    ).query("file==@i")
    parts = []
    for path, idkey in [
        ("cm1_search/results/native_fits.csv", "id"),
        ("cm1_near/results/fits.csv", "id"),
        ("cm1_sufficient/tables/Допуск составов.csv", "file"),
        ("pareto_p1/results/all.csv", "id"),
        ("joint_final/tables/quality.csv", "id"),
    ]:
        x = pd.read_csv(AREA / path)
        x = x[x[idkey] == i].dropna(subset=["alg", "q"])
        if "arm" in x:
            x = x[x.arm == "В"]
        x = x[x["mask"] != "FULL"].copy()
        if "old_bad" in x:
            x["bad"] = x.old_bad - x.rescued
        elif "unrepaired" in x:
            x["bad"] = x.unrepaired
        else:
            x["bad"] = np.nan
        x["mismatch"] = (x.alg != cfg[0]) | (x.k != cfg[1])
        parts.append(x[["mask", "dim", "q", "bad", "mismatch"]])
    return prior, pd.concat(parts, ignore_index=True)


@njit(cache=True)
def maxloss(F, W):
    out = 0.0
    for i in range(len(F)):
        for j in range(i):
            out = max(out, F[i, j] - W[i, j])
    return out


@njit(cache=True)
def local_scores(F, z):
    k = z.max() + 1
    sizes = np.bincount(z, minlength=k)
    sil = 0.0
    bad = 0
    for i in range(len(z)):
        h = z[i]
        if sizes[h] == 1:
            bad += 1
            continue
        sums = np.zeros(k)
        for j in range(len(z)):
            sums[z[j]] += F[i, j]
        a = sums[h] / (sizes[h] - 1)
        b = np.inf
        for g in range(k):
            if g != h:
                b = min(b, sums[g] / sizes[g])
        if max(a, b) > 0:
            sil += (b - a) / max(a, b)
        if b - a <= 0:
            bad += 1
    return sil / len(z), bad / len(z)


def measurements(c, cfg, bank, orig=None, rep=0, labels0=None, strict_mult=None):
    d = c.shape[1]
    bits = old.atom(d)
    F = old.exact_matrix(c, bits)
    y = old.fit(F, cfg)[0] if labels0 is None else labels0
    # Sorting within the groups is faster than ordering every full-space pair for large k.
    metric = geometry if strict_mult else compact_geometry
    g = metric(F, y)
    records = []
    labels = {}
    core = margins(F, y) if strict_mult else None
    for mask, methods in [("FULL", ["full"]), *bank.items()]:
        full = mask == "FULL"
        s = bits if full else old.spec(mask)
        W = F if full else old.exact_matrix(c, s)
        z = y if full else old.fit(W, cfg)[0]
        gm = g if full else metric(F, z)
        sil, bad = local_scores(F, z)
        if "sil" in gm:
            assert abs(sil - gm["sil"]) < 1e-10
        r = dict(
            mask=mask,
            methods="|".join(methods),
            dim=dimension(s, d),
            alg=cfg[0],
            k=cfg[1],
            q=gm["q"],
            c10=gm["c10"],
            sil=sil,
            unjustified=bad,
            loss=0 if full else maxloss(F, W),
            worst=gm["worst"],
            bigq=gm["bigq"],
        )
        if strict_mult and not full:
            upper = (
                gm["q"]
                - g["q"]
                + t.ppf(1 - 0.05 / strict_mult, 7)
                * np.sqrt(7)
                * np.std(gm["jq"] - g["jq"])
            )
            checks = shape_checks(pd.Series(gm), pd.Series(g), upper)
            ix, _ = witness(F, W, y, core > 0.02 + 1e-12)
            lost, rescued = assignments(F, W, y, z, core)
            checks.update(pair=ix < 0, individual=lost == len(rescued))
            r.update(
                cm_failures=",".join(k for k, v in checks.items() if not v),
                unrepaired=lost - len(rescued),
                ga1_tv=r["loss"] <= 0.02 + 1e-12,
            )
        if orig is not None:
            ar, j, _ = chance(orig[mask], z, 91000 + rep)
            r.update(ari=ar, J=j.mean(), weak=(j < 0.5).mean())
        records.append(r)
        labels[mask] = z
    return pd.DataFrame(records), labels


def run(i):
    start = time.monotonic()
    folder = OUT / str(i)
    folder.mkdir(parents=True, exist_ok=True)
    f, raw, names, _, _ = load(i)
    arc = real_dir(i)
    b = pd.read_csv(arc / f"decisions/{i:02}.csv").query("mode=='default'").iloc[0]
    cfg = (b.alg, int(b.k))
    effects, hist = sources(i, cfg)
    bank = nominate(raw, effects, hist)
    arclabel = pd.read_csv(arc / f"labels/{i:02}.csv")
    assert list(f.source_line) == list(arclabel.source_line)
    mult = len(pd.read_csv(AREA / f"cm1_expanded/results/{i}/coverage.csv"))
    if (folder / "labels.npz").exists() and (folder / "native.csv").exists():
        with np.load(folder / "labels.npz") as arc_labels:
            labels = {s: arc_labels[s] for s in ["FULL", *bank]}
            np.testing.assert_array_equal(
                arc_labels["source_line"], f.source_line.to_numpy()
            )
        np.testing.assert_array_equal(labels["FULL"], arclabel.full.to_numpy() - 1)
    else:
        native, labels = measurements(
            raw, cfg, bank, labels0=arclabel.full.to_numpy() - 1, strict_mult=mult
        )
        assert np.isclose(native.iloc[0].q, b.q) and np.isclose(
            native.iloc[0].c10, b.c10
        )
        native.assign(id=i, n=len(f)).to_csv(folder / "native.csv", index=False)
        np.savez_compressed(
            folder / "labels.npz", **labels, source_line=f.source_line.to_numpy()
        )
    c, order = old.canonical(raw, names)
    for j in range(16):
        for model in ["hyper", "multi"]:
            dst = folder / f"{model}_{j:02}.csv"
            if dst.exists():
                cached = pd.read_csv(dst)
                if (
                    list(cached["mask"]) == ["FULL", *bank]
                    and cached.notna().all().all()
                ):
                    continue
            ref = (
                pd.read_csv(arc / f"outer/{i:02}_{model}_{j:02}.csv")
                .query("mode=='joint'")
                .iloc[0]
            )
            x = old.draw(
                c, 8121000 + i * 1000 + j + 100000 * (model == "multi"), model
            )[:, np.argsort(order)]
            data, _ = measurements(x, (ref.alg, int(ref.k)), bank, labels, j)
            assert abs(data.iloc[0].ari - ref.ari) < 1e-10
            tmp = dst.with_suffix(".tmp")
            data.assign(model=model, rep=j, id=i).to_csv(tmp, index=False)
            tmp.replace(dst)
    print(i, len(bank), round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(
            pool.map(
                run,
                [int(i) for i in sys.argv[1:]] or (7, 5, 3, 14, 17, 2, 6, 10, 16, 19),
            )
        )
