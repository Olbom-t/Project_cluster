from screening import IDS, OUT, HERE, Draw, json, np, read

for i in IDS:
    dr = Draw(i, "native")
    path = OUT / str(i)
    core = np.flatnonzero(dr.core_margin > 0.02 + 1e-12)
    x = dr.c[:, np.argsort(dr.order)]
    np.savetxt(
        path / "core.txt",
        np.column_stack([dr.f.source_line.to_numpy(), dr.y, x.sum(1), x])[core],
        fmt="%d",
    )
    masks = read(HERE.parent / "cm1_sufficient/results" / str(i) / "native_masks.csv")
    (path / "fitted.txt").write_text("\n".join(masks["mask"]) + "\n")
    (path / "order.txt").write_text(
        " ".join(map(str, json.loads((path / "input.json").read_text())["order"]))
    )
