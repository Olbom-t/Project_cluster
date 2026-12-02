"""Audit denominators, masks, comparisons and gate boundaries from the delivered tables."""

from outcomes import HERE, OUT, IDS, CONTROL, AREA, read, pd, np, ext, old
from publish_decisions import external_verdict


def main():
    sheets = HERE / "tables"
    s = read(sheets / "Сводка.csv")
    bench = read(sheets / "Общий допуск.csv")
    r = read(sheets / "Полные повторы.csv")
    labels = read(sheets / "Метки.csv")
    dec = bench[bench.method == "CM1.2-D"].set_index("file")
    assert set(s.file) == set(IDS) | {CONTROL}
    assert int(s[s.file.isin(IDS)].n.sum()) == 20953
    assert not labels.duplicated(["file", "source_line"]).any()
    assert len(labels[labels.file.isin(IDS)]) == 20953
    for i in IDS:
        directory = ext.cm.real_dir(i)
        base = read(directory / f"labels/{i:02}.csv")
        current = labels[labels.file == i]
        assert list(current.source_line) == list(base.source_line)
        assert np.array_equal(current["CM1.2-D"], base.full)
        for method in ("mass", "variance", "12.0-D B", "GA1", "CM1.2-D"):
            assert np.array_equal(current[method], base.full)
        z = r[(r.file == i) & (r.method == "CM1.2-D")]
        for v in z.itertuples():
            prev = (
                read(directory / f"outer/{i:02}_{v.model}_{v.rep:02}.csv")
                .query("mode=='joint'")
                .iloc[0]
            )
            assert np.allclose(
                [v.ARI - v.delta_ARI, v.J - v.delta_J],
                [prev.ari, prev.peer],
                atol=1e-12,
            )
            if not v.reduced:
                assert abs(v.delta_ARI) < 1e-12 and abs(v.delta_J) < 1e-12
            else:
                from outcomes import Draw, chance

                dr = Draw(i, v.tag)
                dr.evaluate_methods(["CM1.2-D"])
                winner = min(
                    (k for k, x in dr.rows.items() if x["accepted"]),
                    key=lambda k: (dr.rows[k]["dim"], dr.rows[k]["q"], dr.local(k)),
                )
                assert winner == v.mask
                ar, pe, _ = chance(
                    base.full.to_numpy() - 1, dr.reduced_labels(winner), 91000 + v.rep
                )
                assert np.allclose([ar, pe.mean()], [v.ARI, v.J], atol=1e-12)
        _, raw, _, _ = ext.data(i)
        assert dec.loc[i, "dim"] == raw.shape[1] - 1
    n = read(OUT / str(CONTROL) / "native.csv").iloc[0]
    z = r[(r.file == CONTROL) & (r.method == "CM1.2-D")].copy()
    assert len(z) == 32 and not z.duplicated(["model", "rep"]).any()
    assert external_verdict(n, z) == dec.loc[CONTROL, "outcome"]
    for rr in z.itertuples():
        folder = OUT / str(CONTROL)
        t = read(folder / (rr.tag + "_masks.csv"))
        cand = t[t["mask"] == rr.mask].iloc[0] if rr.reduced else None
        if rr.reduced:
            assert cand.accepted and np.isclose(rr.q, cand.q) and rr.dim == cand["dim"]
    # Decision-unit examples only. Keep the data and candidate search unchanged.
    win = n.copy()
    win.qpath = True
    win.cpath = False
    win.reduced = True
    artificial = pd.DataFrame(
        [
            dict(
                model=m,
                ARI=1.0,
                J=1.0,
                slack_q=0.01,
                slack_c10=0.02,
                slack_sil=0.02,
                slack_bigq=0.01,
                slack_worst=0.01,
                delta_ARI=0.0,
                delta_J=0.0,
                gain_Q=0.012,
                gain_C=0.0,
                reduced=True,
            )
            for m in ["hyper", "multi"]
            for _ in range(16)
        ]
    )
    assert external_verdict(win, artificial) == "улучшающее сокращение"
    assert (
        external_verdict(win, artificial.assign(gain_Q=0.0)) == "достаточное сокращение"
    )
    assert external_verdict(win, artificial.assign(delta_J=-0.021)) == "полный профиль"
    rare = artificial.copy()
    rare.loc[rare.index[:2], "reduced"] = False
    assert external_verdict(win, rare) == "полный профиль"
    print(
        "Verified 20,953 real precincts, ten reference partitions, paired replays, control-mask evidence and all three decision gates."
    )


if __name__ == "__main__":
    main()
