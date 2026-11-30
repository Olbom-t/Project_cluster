from criterion import HERE, old, np, decide
from generation_ol import (
    generate,
    evaluate,
    setting,
    key,
    load,
    pd,
    write,
    risks,
    extra,
    screen,
    feat,
    SC,
)
from automatic import evaluate_set, local_check
from common_fs import real_dir
from tempfile import TemporaryDirectory
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, time
from sklearn.metrics import adjusted_rand_score

OUT = HERE / "results"
SCENARIOS = (3, 5, 6, 8, 9, 10, 11, 12, 13, 14)
DEV = tuple(pd.read_csv(HERE / "SPLIT.csv").query("development").ID.astype(int))


def src(i):
    if i not in DEV:
        raise ValueError("Reserved campaign")
    return load(i)


def read(p):
    return pd.read_csv(p, dtype={"s": str, "nom": str})


def structural(c, s, order):
    rows, labels = evaluate(c, old.backmap(s, order))
    r = setting(rows)[0]
    return r, labels[key(r)]


def real(i, model=None, j=0):
    path = OUT / "real" / f"{i:02}"
    dest = path / ("native.csv" if model is None else f"{model}_{j:02}.csv")
    if dest.exists():
        return
    start = time.perf_counter()
    f, raw, ids, _, _ = src(i)
    c, order = old.canonical(raw, ids)
    atom = old.atom(len(ids))
    ref = read(real_dir(i) / f"decisions/{i:02}.csv").query("mode=='default'").iloc[0]
    orig_labels = read(real_dir(i) / f"labels/{i:02}.csv")
    assert list(f.source_line) == list(orig_labels.source_line)
    if model is not None:
        x = old.draw(c, 8121000 + 1000 * i + j + 100000 * (model == "multi"), model)
        raw = x[:, np.argsort(order)]
        c, order = old.canonical(raw, ids)
    s, nom, ds, features, pairs = decide(raw, diagnostics=model is None)
    summary = dict(
        file=i,
        model=model or "native",
        rep=j,
        n=len(raw),
        d=len(ids),
        s=old.name(s),
        nom=old.name(nom),
        dim=old.coords(s, len(ids)),
        reduced=s != atom,
        **ds,
    )
    if model is None:
        if s == atom:
            r, y = ref, orig_labels.full.to_numpy() - 1
        else:
            r, y = structural(c, s, order)
        for v in (
            "alg",
            "k",
            "q",
            "c5",
            "c10",
            "c15",
            "c20",
            "median",
            "q90",
            "big",
            "bigq",
            "worst",
            "sil",
        ):
            field = "worst_group_q" if v == "worst" else v
            summary[field] = r[v]
            summary["base_" + field] = ref[v]
        summary.update(
            ARI_base=adjusted_rand_score(orig_labels.full, y),
            maxloss=0.0 if s == atom else ds["nom_maxloss"],
            loss99=0.0 if s == atom else ds["nom_loss99"],
            reconstruction=0.0 if s == atom else ds["nom_rec"],
        )
        write(
            path / "labels.csv",
            f[["source_line", "uik"]].assign(
                file=i, full=orig_labels.full.to_numpy(), primary=y + 1
            ),
        )
        if features:
            write(
                path / "features.csv",
                [dict(file=i, name=ids[r["column"] - 1], **r) for r in features],
            )
            write(path / "pairs.csv", [dict(file=i, **r) for r in pairs])
        write(
            path / "columns.csv",
            [
                dict(
                    file=i,
                    column=h + 1,
                    name=name,
                    block=next((v for v in s if v >> h & 1), 0),
                )
                for h, name in enumerate(ids)
            ],
        )
    else:
        original = read(path / "native.csv").iloc[0]
        arc = (
            read(real_dir(i) / f"outer/{i:02}_{model}_{j:02}.csv")
            .query("mode=='joint'")
            .iloc[0]
        )
        if s == atom:
            ident = (arc.alg, int(arc.k))
            y = None
        else:
            r, y = structural(c, s, order)
            ident = key(r)
        if s == atom and not original.reduced:
            ari = arc.ari
        else:
            base = read(path / "labels.csv").primary.to_numpy() - 1
            if y is None:
                y = old.fit(old.exact_matrix(c, atom), ident)[0]
            ari = adjusted_rand_score(base, y)
        summary.update(
            alg=ident[0],
            k=ident[1],
            ARI=ari,
            base_ARI=arc.ari,
            same_structure=ident == (original.alg, original.k),
            same=old.name(s) == original.s,
            same_nom=old.name(nom) == original.nom,
            same_status=ds["status"] == original.status,
            same_reference=ds["reference"] == original.reference,
        )
    summary["seconds"] = time.perf_counter() - start
    write(dest, [summary])


def fresh(sc, j, n):
    vals = [generate(sc, 4 * j + b, 4100 + n) for b in range(n // 100)]
    return np.vstack([v[0] for v in vals]), None if vals[0][
        2
    ] is None else np.concatenate([v[2] for v in vals])


def synth(sc, j, n):
    path = OUT / "synthetic" / f"{sc:02}_{n}_{j:02}.csv"
    if path.exists():
        return
    start = time.perf_counter()
    raw, z = fresh(sc, j, n)
    names = [f"x{k + 1}" for k in range(raw.shape[1])]
    c, order = old.canonical(raw, names)
    atom = old.atom(len(names))
    s, nom, ds, features, pairs = decide(raw, diagnostics=True)
    if features:
        write(
            OUT / "synthetic_features" / path.name,
            [dict(sc=sc, rep=j, n=n, **r) for r in features],
        )
        write(
            OUT / "synthetic_pairs" / path.name,
            [dict(sc=sc, rep=j, n=n, **r) for r in pairs],
        )
    masks = dict(full=atom, TD1=s, nominee=nom)
    grid, labels = evaluate(c)
    ref = setting(grid)[0]
    if n == 100 and j < 4:
        checked, _, _ = old.search(c)
        bank = {ms for ms in checked if 0 < old.coords(ms, len(names)) < len(names) - 1}
        lg, simple, _, _ = screen(
            c,
            bank | set(extra(c)) | {tuple(x for x in atom if x != b) for b in atom},
            order,
        )
        pipe = old.Pipeline(raw, names)
        masks.update(
            A=pipe.external(pipe.run(assignments_only=True)["A"][0]),
            risk=old.remap(
                min(risks(c, bank).items(), key=lambda kv: (kv[1][0], kv[0]))[0], order
            ),
            LG1=old.remap(local_check(c, lg), order),
            laplacian=old.remap(simple["laplacian"], order),
        )
        ss, _ = feat.candidates(c, ref)
        f = pd.DataFrame(dict(source_line=np.arange(n) + 2, uik=np.arange(n) + 1))
        with TemporaryDirectory() as tmp:
            choices, _ = evaluate_set(
                sc * 100 + j, f, raw, names, c, order, ref, labels, ss, Path(tmp)
            )
        masks["12D_B"] = old.spec(
            next(r["s"] for r in choices if r["mode"] == "adaptive")
        )
    known_alg = "medoids" if sc == 3 else "hierarchy"
    cache = {}
    rows = []
    for role, ms in masks.items():
        if ms not in cache:
            r, y = (ref, labels[key(ref)]) if ms == atom else structural(c, ms, order)
            loss = old.losses(raw, ms)["maxloss"] if ms != atom else 0.0
            dat = dict(
                k=r["k"],
                alg=r["alg"],
                q=r["q"],
                c10=r["c10"],
                loss=loss,
                ARI_auto=np.nan,
                ARI_known=np.nan,
                J_auto=np.nan,
                J_known=np.nan,
            )
            if z is not None:
                true_k = len(set(z))
                yy = old.fit(
                    old.exact_matrix(c, old.backmap(ms, order)), (known_alg, true_k)
                )[0]
                for m, v in [("known", yy), ("auto", y)]:
                    dat["ARI_" + m] = adjusted_rand_score(z, v)
                    tab = pd.crosstab(z, v).to_numpy()
                    mat = tab / (tab.sum(0)[None, :] + tab.sum(1)[:, None] - tab)
                    dat["J_" + m] = mat.max(1).min()
                    if sc in (10, 13):
                        dat["coarse_" + m] = adjusted_rand_score(z // 2, v)
            cache[ms] = dat
        rows.append(
            dict(
                sc=sc,
                scenario=SC[sc],
                n=n,
                rep=j,
                role=role,
                s=old.name(ms),
                nom=old.name(nom),
                reduced=ms != atom,
                dim=old.coords(ms, len(names)),
                **cache[ms],
                **ds,
            )
        )
    for row in rows:
        row["seconds_file"] = time.perf_counter() - start
    write(path, rows)


def run(which, workers):
    if which == "real":
        jobs = [(i,) for i in DEV]
    elif which == "outer":
        jobs = [(i, m, j) for j in range(16) for m in ("hyper", "multi") for i in DEV]
    else:
        jobs = [(sc, j, 100) for j in range(32) for sc in SCENARIOS] + [
            (sc, j, 400) for j in range(32) for sc in (3, 5)
        ]
    fn = synth if which == "synth" else real
    with ProcessPoolExecutor(workers) as p:
        futures = {p.submit(fn, *job): job for job in jobs}
        for fut in as_completed(futures):
            fut.result()
            print(which, *futures[fut], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["real", "outer", "synth"])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    run(args.mode, args.workers)
