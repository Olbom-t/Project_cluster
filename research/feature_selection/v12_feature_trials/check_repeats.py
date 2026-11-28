"""Repeat nomination, structure selection and final confirmation in each outer draw."""

from common_fs import *
from confirm import measure, nominee
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor, as_completed


def picked(table, order, base):
    yes = table[table.accept].to_dict("records")
    return (
        min(
            yes,
            key=lambda r: (r["dim"], r["loss99"], old.backmap(old.spec(r["s"]), order)),
        )
        if yes
        else base
    )


def precision_choice(i):
    cand = (
        read("B_candidates", i, "B0")
        .query("mode=='adaptive'")
        .drop_duplicates("s")
        .copy()
    )
    b = read("summary", i, "B0").iloc[0]
    p = read("summary", i, "P").iloc[0]
    if p.applicable:
        cand.loc[cand.s == p.s, "accept"] = p.long_accept
    _, c, names, _, _ = load(i)
    a, order = old.canonical(c, names)
    return picked(
        cand,
        order,
        dict(s=old.name(old.atom(len(names))), alg=b.base_alg, k=int(b.base_k)),
    )


def outer(i, model, j, arms):
    f, c, names, _, _ = load(i)
    c, oi = old.canonical(c, names)
    x = old.draw(c, 71000000 + 2500 * i + 1000 * (model == "multi") + j, model)
    raw = x[:, np.argsort(oi)]
    a, order = old.canonical(raw, names)
    scores, labs = evaluate(a)
    ref = setting(scores)[0]
    bk = key(ref)
    bits = old.atom(a.shape[1])
    winners, meta = feat.candidates(a, ref)
    bank = sorted({r["s"] for r in meta})
    old.data = lambda code: (f, raw, names)
    out = []
    computed = {}
    with TemporaryDirectory() as folder:
        feat.OUT = study.OUT = Path(folder)
        code = f"{i:02}"
        study.save("labels", code, f.assign(full=labs[bk] + 1))
        for arm in sorted(set(arms) | {"B0"}):
            win = winners
            if arm == "R":
                risk = risks(a, bank)
                win = sorted(
                    sorted(bank, key=lambda s: (risk[s][0], s))[: len(winners)]
                )
            if arm == "L":
                extras = set(extra(a)) - set(bank)
                extras = {
                    s for s in extras if 0 < old.coords(s, a.shape[1]) < a.shape[1] - 1
                }
                win = (
                    legacy_rank(meta + pilot_rows(a, ref, extras))
                    if extras
                    else winners
                )
            if tuple(win) not in computed:
                feat.run(i, prepared=(ref, labs, win, meta))
                cand = pd.read_csv(
                    Path(folder) / "B_candidates" / f"{code}.csv", dtype={"s": str}
                )
                tab = cand[cand["mode"] == "adaptive"].copy()
                choice = (
                    pd.read_csv(
                        Path(folder) / "B_choices" / f"{code}.csv", dtype={"s": str}
                    )
                    .query("mode=='adaptive'")
                    .iloc[0]
                    .to_dict()
                )
                YY = (
                    pd.read_csv(
                        Path(folder) / "B_labels" / f"{code}_adaptive.csv"
                    ).label.to_numpy()
                    - 1
                )
                computed[tuple(win)] = (cand, tab, choice, YY)
            cand, tab, choice, yy = computed[tuple(win)]
            if arm == "P":
                row = nominee(cand)
                tab = tab.copy()
                if row is not None:
                    measurements, _ = measure(
                        a,
                        order,
                        ref,
                        row,
                        len(cand.drop_duplicates(["s", "alg", "k"])),
                        1000000 + ((i * 2 + (model == "multi")) * 8 + j) * 2500,
                    )
                    tab.loc[tab.s == row.s, "accept"] = measurements["long_accept"]
                choice = picked(tab, order, dict(s=old.name(bits), alg=bk[0], k=bk[1]))
                yy = old.fit(
                    old.exact_matrix(a, old.backmap(old.spec(choice["s"]), order)),
                    (choice["alg"], int(choice["k"])),
                )[0]
                prior = precision_choice(i)
                z = old.fit(
                    old.exact_matrix(c, old.backmap(old.spec(prior["s"]), oi)),
                    (prior["alg"], int(prior["k"])),
                )[0]
            else:
                prior = read("summary", i, arm).iloc[0]
                z = (
                    pd.read_csv(
                        OUTPUT / arm / "B_labels" / f"{code}_adaptive.csv"
                    ).label.to_numpy()
                    - 1
                )
            out.append(
                dict(
                    file=i,
                    model=model,
                    repeat=j,
                    arm=arm,
                    s=choice["s"],
                    k=choice["k"],
                    alg=choice["alg"],
                    reduced=old.coords(old.spec(choice["s"]), len(names))
                    < len(names) - 1,
                    same_s=choice["s"] == prior["s"],
                    same_structure=choice["alg"] == prior["alg"]
                    and choice["k"] == prior["k"],
                    ARI=old.overlap(z, yy)[0],
                )
            )
    write(OUTPUT / "replays" / f"{i:02}_{model}_{j}.csv", out)
    return i, model, j


def main():
    todo = []
    for i in IDS:
        b = read("summary", i, "B0").iloc[0]
        arms = []
        for arm in ("R", "L"):
            x = read("summary", i, arm).iloc[0]
            if x.s != b.s and (x.reduced or b.reduced):
                arms.append(arm)
        if precision_choice(i)["s"] != b.s:
            arms.append("P")
        if i in (100, 142):
            arms += ["R", "L", "P"]
        if arms:
            for model in ("hyper", "multi"):
                for j in range(8):
                    path = OUTPUT / "replays" / f"{i:02}_{model}_{j}.csv"
                    if not path.exists() or set(pd.read_csv(path).arm) != set(arms) | {
                        "B0"
                    }:
                        todo.append((i, model, j, arms))
    with ProcessPoolExecutor(2) as pool:
        for future in as_completed([pool.submit(outer, *args) for args in todo]):
            print("replay", future.result(), flush=True)


if __name__ == "__main__":
    main()
