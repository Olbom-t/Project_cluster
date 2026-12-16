from check import *


def read(name):
    return pd.read_csv(out / (name + ".csv"))


def write(a, name):
    a.to_csv(out / (name + ".csv"), index=False)


def average(df, keys, weight):
    rows = []
    for labels, g in df.groupby(keys):
        r = dict(zip(keys, labels))
        for col in df.columns.difference(keys + ["id", "n", "rep"]):
            w = weight(g, col)
            sel = g[col].notna()
            r[col] = np.average(g.loc[sel, col], weights=w[sel])
        rows.append(dict(id=0, **r))
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def aggregate():
    m = read("metrics")
    assert len(m) == 13 * (5 + 7 * 8)
    keys = ["id", "state", "tag", "model"]
    a = m.drop(columns="rep").groupby(keys).mean()
    a["worst"] = m.groupby(keys).c10.min()
    a["passnum"] = m.assign(ok=m.c10 >= 0.95).groupby(keys).ok.sum()
    write(a.reset_index(), "means")
    p = (
        read("party")
        .drop(columns="rep")
        .groupby(keys + ["pos", "party"])
        .mean()
        .reset_index()
    )
    write(p, "party_means")
    axes = (
        read("axes").drop(columns="rep").groupby(keys + ["axis"]).mean().reset_index()
    )
    axes = average(
        axes,
        keys[1:] + ["axis"],
        lambda g, col: g.n if col == "aligned" else g.n * g.aligned,
    )
    write(axes.drop(columns="n"), "axis_means")
    b = read("macro").drop(columns="rep").groupby(["id", "model"]).mean().reset_index()
    b = average(b, ["model"], lambda g, col: np.ones(len(g)))
    write(b, "macro_means")
    rows = []
    for i in [0] + ids:
        for state, tag in [
            ("X", "X3"),
            ("CV", "G3"),
            ("CV", "M0"),
            ("FIX", "G3"),
            ("REFIT", "G3"),
            ("FIX", "M0"),
            ("REFIT", "M0"),
        ]:

            def r(h):
                return a.loc[
                    i, "FIX" if h == "O" and state == "REFIT" else state, tag, h
                ]

            H, M, O = r("H"), r("M"), r("O")
            rows.append(
                dict(
                    id=i,
                    tag=tag,
                    state=state,
                    n=O.n,
                    orig=O.c10,
                    H=H.c10,
                    minH=H.worst,
                    M=M.c10,
                    minM=M.worst,
                    passes=H.passnum + M.passnum,
                    success=int(min(H.c10, M.c10, O.c10) >= 0.95),
                )
            )
    write(pd.DataFrame(rows), "target")
    diff = []
    for i in [0] + ids:
        for h in "OHM":
            x = a.loc[i, "X", "X3", h]
            y = a.loc[i, "CV", "G3", h]
            diff.append(
                dict(
                    id=i,
                    model=h,
                    **{
                        k: y[k] - x[k]
                        for k in [
                            "mae",
                            "median",
                            "q95",
                            "c2",
                            "c5",
                            "c10",
                            "c15",
                            "pairMAE",
                            "bias",
                            "drift",
                        ]
                    },
                )
            )
    write(pd.DataFrame(diff), "effects")


if __name__ == "__main__":
    aggregate()
