"""Frozen, file-oriented validation CLI. Only an explicit manifest can supply input."""

import argparse, csv, hashlib, json, os, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from method import (
    ROOT,
    MODELS,
    stage_a,
    v,
    seed,
    selection,
    candidates,
    compare,
    assess,
    overlap,
    interval,
)
from diagnostics import features, modality


def load_input(mapping):
    path = Path(mapping["file"])
    if path.stat().st_size > 256 * 1024**2:
        raise ValueError("CSV exceeds 256 MiB")
    with path.open("rb") as source:
        h = hashlib.file_digest(source, "sha256").hexdigest()
    if h != mapping["sha256"]:
        raise ValueError("Input checksum differs from manifest")
    opts = mapping["votes"]
    uid = mapping["id"]
    valid = mapping["valid"]
    if not 2 <= len(opts) <= 64 or len(set([uid, valid] + opts)) != len(opts) + 2:
        raise ValueError("Ambiguous mapping")
    result = []
    counts = []
    exclusions = []
    seen = set()
    remote = set(mapping.get("documented_remote_ids", []))
    if remote and not mapping.get("remote_source"):
        raise ValueError("Remote-voting source required")
    with path.open(encoding=mapping.get("encoding", "utf-8-sig"), newline="") as src:
        reader = csv.DictReader(src, delimiter=mapping.get("delimiter", ";"))
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not set([uid, valid] + opts) <= set(
            headers
        ):
            raise ValueError("Missing or repeated column")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"Malformed row {line}")
            key = row[uid].strip()
            n = int(row[valid])
            x = [int(row[a]) for a in opts]
            if min(x) < 0 or sum(x) != n or n > 10**9:
                raise ValueError(f"Vote totals at {line}")
            if not key or key in seen:
                raise ValueError(f"Empty or repeated ID at {line}")
            seen.add(key)
            if n == 0 or key in remote:
                exclusions.append(
                    dict(
                        line=line,
                        id=key,
                        reason="zero_valid" if n == 0 else "documented_remote",
                    )
                )
                continue
            result.append(dict(line=line, id=key, valid=n))
            counts.append(x)
            if len(counts) > 5000:
                raise ValueError(
                    "More than 5000 valid precincts; memory envelope exceeded"
                )
    if not remote <= seen:
        raise ValueError("Unknown remote-voting ID")
    n = len(counts)
    if not 60 <= n <= 5000:
        raise ValueError("Outside validated size envelope [60,5000]")
    return (
        pd.DataFrame(result),
        np.asarray(counts, np.int64),
        pd.DataFrame(exclusions, columns=["line", "id", "reason"]),
    )


def choose_features(c, ident, base=8800000):
    if c.shape[1] == 2:
        return (
            "full",
            "full",
            [],
            pd.DataFrame(columns=["spec", "loss99", "reconstruction"]),
        )
    train, hold = v.panels(len(c))
    pairs = candidates(c[train])
    s = pairs.iloc[0].spec
    gates = [compare(c[hold], s, ident, base)]
    if gates[0]["minimal"]:
        gates.append(compare(c, s, ident, base + 10000))
    ok = len(gates) == 2 and gates[-1]["minimal"]
    return s if ok else "full", s, gates, pairs


def homogeneity(c, y, groups, theta):
    from scipy.spatial.distance import pdist

    p = stage_a.shares(c)
    rows = []
    fold = np.random.default_rng(7649).permutation(len(c)) % 8
    # Simultaneous one-sided bounds within this file; cells with too few pairs remain unknown.
    for group in groups:
        g = group["cluster"]
        ix = np.flatnonzero(y == g)
        values = []
        for j in range(8):
            sub = ix[fold[ix] != j]
            if len(sub) < 2:
                break
            values.append(np.quantile(0.5 * pdist(p[sub], "cityblock"), 0.95))
        bound = (
            np.nan
            if len(values) < 8
            else min(
                1.0,
                group["q95"]
                + t.ppf(1 - 0.05 / len(groups), 7) * np.sqrt(7) * np.std(values),
            )
        )
        group = dict(group)
        group.update(
            q95_upper=bound,
            absolute_pass=bool(
                theta is not None and np.isfinite(bound) and bound <= theta
            ),
        )
        rows.append(group)
    return pd.DataFrame(rows)


def execute(mapping, out, theta, outer=16):
    ids, c, exclusions = load_input(mapping)
    ident = selection(c)
    s, challenger, gates, pairs = choose_features(c, ident)
    y, q, groups = assess(c, s, ident)
    y0, _, _ = assess(c, "full", ident)
    gs = homogeneity(c, y, groups, theta)
    size = gs.n.to_numpy()
    large = size.argmax()
    draws = []
    peerrows = []
    grouprows = []
    for h, m in enumerate(MODELS):
        for r in range(outer):
            x = stage_a.draw(c, seed(17000000, m, r), m)
            b = 21000000 + h * 2000000 + r * 40000
            alg = selection(x, base=b)
            sp, cand, _, _ = choose_features(x, alg, base=b + 12000)
            z, oq, _ = assess(x, sp, alg)
            # All references evaluated on the same external counts.
            cache = {(sp, alg): z}

            def label_only(spec, params):
                if (spec, params) not in cache:
                    cache[spec, params] = v.fit(
                        v.dist(stage_a.shares(x), spec), params
                    )[0]
                return cache[spec, params]

            fixed = label_only(s, ident)
            retune = label_only(s, alg)
            full_outer = label_only("full", alg)
            ar, pe, gj = overlap(y, z)
            arfix = overlap(y, fixed)[0]
            peerrows.append(pe)
            grouprows.append(gj)
            draws.append(
                dict(
                    model=m,
                    rep=r,
                    series=r // 8,
                    algorithm=alg[0],
                    k=alg[1],
                    candidate=cand,
                    spec=sp,
                    full_pipeline=ar,
                    fixed=arfix,
                    resolution_only=overlap(y, retune)[0],
                    full_reference=overlap(y0, full_outer)[0],
                    delta=ar - arfix,
                    q95=oq["q95"],
                )
            )
    raw = pd.DataFrame(draws)
    gr = np.array(grouprows)
    pe = np.array(peerrows)
    support = np.ones(len(gs), bool)
    stable = True
    feature_reproduced = True
    baseline_noninferior = True
    for h, m in enumerate(MODELS):
        mm = raw.model == m
        dat = raw[mm]
        stable &= interval(dat.delta, 0.025)[0] >= -0.02
        baseline_noninferior &= (
            interval(dat.full_pipeline - dat.full_reference, 0.025)[0] >= -0.02
        )
        for j in range(0, outer, 8):
            ix = np.flatnonzero(mm)[j : j + 8]
            # Treat unresolved singleton environments as weak.
            vals = pe[ix]
            cnt = np.isfinite(vals).sum(0)
            peer = np.nansum(vals, axis=0) / np.maximum(cnt, 1)
            ids[f"peer_{m}_{j // 8}"] = peer
            lower = np.array([v.lower(g) for g in gr[ix].T])
            gs[f"J_lower_{m}_{j // 8}"] = lower
            gs[f"J_{m}_{j // 8}"] = gr[ix].mean(0)
            support &= lower >= 0.5
            stable &= lower[large] >= 0.5 and np.mean(peer < 0.5) <= 0.5
        # Exact one-sided binomial bound: a majority must choose the same operation.
        from scipy.stats import beta

        hits = int((dat.spec == s).sum())
        lb = beta.ppf(0.025, hits, len(dat) - hits + 1) if hits else 0.0
        feature_reproduced &= lb > 0.5
    stable &= sum(support & (size >= 2)) >= 2
    dip, pvalue = modality(c)
    good = gs.absolute_pass.all()
    result = dict(
        n=len(c),
        d=c.shape[1],
        algorithm=ident[0],
        k=ident[1],
        chosen=s,
        candidate=challenger,
        quality=q,
        theta=theta,
        homogeneous=bool(good),
        stable=bool(stable),
        feature_reproduced=bool(feature_reproduced),
        useful_compression=bool(
            s != "full" and baseline_noninferior and feature_reproduced
        ),
        common_groups=int(sum(support & (size >= 2))),
        modality_p=pvalue,
        typology_supported=bool(good and stable and pvalue < 0.05),
        technical=True,
    )
    warnings = []
    if theta is None:
        warnings.append("Абсолютный уровень сходства не согласован.")
    elif not good:
        warnings.append(
            "Однородность подтверждена лишь для части групп или ни для одной."
        )
    if not stable:
        warnings.append("Устойчивость полной типологии не подтверждена.")
    if pvalue >= 0.05:
        warnings.append(
            "Контрольная проекция совместима с одномодальным распределением."
        )
    if s != "full" and not result["useful_compression"]:
        warnings.append(
            "Полезность сокращения не подтверждена при повторе всей процедуры."
        )
    result["warnings"] = warnings
    ids["group"] = y
    for j, name in enumerate(mapping["votes"]):
        ids["share | " + name] = c[:, j] / c.sum(1)
    tables = {
        "assignments": ids,
        "clusters": gs,
        "features": features(c, mapping["votes"], ident),
        "candidate_pairs": pairs,
        "gates": pd.DataFrame(gates),
        "outer": raw,
        "exclusions": exclusions,
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, df in tables.items():
        df.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(
        out / "tables.xlsx",
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_formulas": False, "strings_to_urls": False}
        },
    ) as w:
        for name, df in tables.items():
            df.to_excel(w, sheet_name=name, index=False)
    (out / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=lambda x: x.item()),
        encoding="utf-8",
    )
    return result


def main():
    import shutil

    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--confirm-eight", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if args.output.exists():
        raise ValueError("Choose a fresh output directory")
    theta = manifest["theta"]
    if theta is not None and not 0 < theta <= 1:
        raise ValueError("theta must be in (0,1]")
    files = manifest["files"]
    if not files or len({f["sha256"] for f in files}) != len(files):
        raise ValueError("Empty or repeated files")
    if args.confirm_eight:
        if len(files) != 8:
            raise ValueError("Independent series requires exactly eight inputs")
        archive = pd.read_csv(ROOT.parent / "inventory.csv")
        known = set(archive.sha256)
        for f in (ROOT.parent / "v4" / "results").glob("*/input.json"):
            known.add(json.loads(f.read_text())["sha256"])
        if any(f["sha256"] in known for f in files):
            raise ValueError("Development input in independent series")
    import platform, time, threading, psutil

    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.manifest, args.output / "manifest.json")
    reports = []
    for i, f in enumerate(files):
        m = dict(f, file=str(args.manifest.resolve().parent / f["file"]))
        stop = threading.Event()
        process = psutil.Process()
        peak = [process.memory_info().rss]

        def monitor():
            while not stop.wait(0.2):
                peak[0] = max(peak[0], process.memory_info().rss)

        worker = threading.Thread(target=monitor, daemon=True)
        worker.start()
        start = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                dest = Path(tmp) / "complete"
                r = execute(m, dest, theta)
                if len(pd.read_csv(dest / "assignments.csv")) != r["n"]:
                    raise ValueError("Incomplete coverage")
                os.rename(dest, args.output / f"{i + 1:02d}")
        except (ValueError, KeyError, OSError, MemoryError, ArithmeticError) as err:
            r = dict(technical=False, error=str(err))
        finally:
            stop.set()
            worker.join()
        r.update(
            seconds=time.perf_counter() - start,
            peak_MiB=peak[0] / 1024**2,
            platform=platform.platform(),
            sha256=f["sha256"],
        )
        reports.append(r)
        batch = args.output / "batch.json"
        temp = batch.with_suffix(".tmp")
        temp.write_text(
            json.dumps(
                reports, ensure_ascii=False, indent=2, default=lambda x: x.item()
            ),
            encoding="utf-8",
        )
        temp.replace(batch)
    if not all(r["technical"] for r in reports):
        raise SystemExit("See batch.json for technical failures")


if __name__ == "__main__":
    main()
