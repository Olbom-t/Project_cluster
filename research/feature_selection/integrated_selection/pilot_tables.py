"""Small tables from completed fits. Count information-compatible partitions without fitting."""

from functools import lru_cache
from integrated import (
    A,
    OUT,
    PILOT,
    pd,
    np,
    labels,
    archive,
    load,
    signatures,
    LIMIT,
    diameter,
    positions,
    dimension,
    old,
)


def counts(D):
    # Polynomials in z, coefficient b counts partitions into b cliques.
    d = len(D)

    @lru_cache(None)
    def poly(s):
        if not s:
            return (1,)
        i = (s & -s).bit_length() - 1
        rest = s ^ (1 << i)
        scope = sum(1 << j for j in positions(rest) if D[i, j] <= LIMIT)
        sub = scope
        co = [0] * (s.bit_count() + 1)
        while True:
            if diameter((sub,), D) <= LIMIT:
                for k, v in enumerate(poly(rest ^ sub)):
                    co[k + 1] += v
            if not sub:
                break
            sub = (sub - 1) & scope
        return tuple(co)

    return poly((1 << d) - 1)


def summarize(ids):
    short = []
    hist = A / "dimensional_selection/tables"
    a = pd.read_csv(hist / "by_dimension.csv")
    links = pd.read_csv(A / "stable_links/tables/summary.csv")
    hold = pd.read_csv(hist / "holdout.csv", dtype={"mask": str})
    native = pd.read_csv(hist / "candidates.csv")
    series = []
    search = []
    for i in ids:
        out = OUT / str(i)
        b = pd.read_csv(out / "bank.csv", dtype={"mask": str})
        ctrl = pd.read_csv(out / "control.csv").iloc[0]
        base = a[a.id == i]
        l = links[links.id == i]
        for c in [
            "q",
            "c10",
            "sil",
            "worst",
            "unjustified",
            "hyper_ari",
            "multi_ari",
            "hyper_J",
            "multi_J",
        ]:
            np.testing.assert_allclose(
                ctrl[c], l[l.arm == "control"].iloc[0][c], atol=1e-10
            )
        data = load(i)[1]
        views = labels(archive(i, "native"))
        p = data / data.sum(1, keepdims=True)
        fold = np.random.default_rng(97831).permutation(len(p)) % 8
        matrices = [signatures(p, y, fold)[0] for y in views]
        one = counts(matrices[0])
        many = counts(np.max(matrices, axis=0))
        assert one[-1] == many[-1] == 1
        audit = (
            pd.read_csv(out / "audit.csv")
            if (out / "audit.csv").exists()
            else pd.DataFrame(columns=["dim"])
        )
        cert = (
            pd.read_csv(out / "certificates.csv")
            if (out / "certificates.csv").exists()
            else []
        )
        for k in range(2, len(one) - 1):
            search.append(
                dict(
                    id=i,
                    dim=k - 1,
                    one=one[k],
                    panel=many[k],
                    audit=sum(audit.dim == k - 1),
                    certificates=len(cert) if k == len(one) - 2 else 0,
                    tested_complete=sum(
                        (b.dim == k - 1)
                        & (b.diam <= LIMIT)
                        & b["mask"].map(
                            lambda x: sum(old.spec(x)) == (1 << p.shape[1]) - 1
                        )
                    ),
                )
            )
        short.append(
            dict(
                id=i,
                n=ctrl.n,
                bank=len(b),
                multiblock=b.blocks.map(
                    lambda q: sum("+" in z for z in q.split("|")) > 1
                ).sum(),
                single=(b.one_diam <= LIMIT).sum(),
                panel=(b.diam <= LIMIT).sum(),
                both=((b.diam <= LIMIT) & (b.candidate_diam <= LIMIT)).sum(),
                form=(b.point_fail == "-").sum(),
                q_uncertain=(b.q_status == "uncertain").sum(),
                cm_individual=(b.unrepaired > 0).sum(),
                only_individual=(b.failures == "individual").sum(),
                exact_9=((b.hyper_exact >= 9) & (b.multi_exact >= 9)).sum(),
                either_9=((b.hyper_either >= 9) & (b.multi_either >= 9)).sum(),
                native=b.native_ok.sum(),
                fresh=b.prospective.sum(),
                joint_n=ctrl.joint_n,
            )
        )
        fields = [
            "dim",
            "k",
            "alg",
            "q",
            "c10",
            "worst",
            "sil",
            "unjustified",
            "mask",
            "loss",
            "unrepaired",
        ]

        def add(source, row, series_id, **extra):
            rec = dict(
                id=i,
                source=source,
                stream=series_id,
                **{c: row.get(c, np.nan) for c in fields},
            )
            if series_id == "a18":
                h = hold[(hold.id == i) & (hold["mask"] == row["mask"])]
                if len(h):
                    assert len(h) == 2
                    for _, z in h.iterrows():
                        rec[z.model + "_ari"] = z.HM_ARI
                        rec[z.model + "_J"] = z.J
                else:
                    rec["stream"] = "NA"
            else:
                for c in ("hyper_ari", "multi_ari", "hyper_J", "multi_J"):
                    rec[c] = row[c]
            rec.update(extra)
            series.append(rec)

        for _, r in base.iterrows():
            add(
                "12.0-D" if r["mask"] == "FULL" else "a18d560b",
                r,
                "a18",
                default_a18=r.practical_default,
            )
        for _, r in l[l.arm.isin(["control", "joint"])].iterrows():
            add(
                "12.0-D / выход" if r.arm == "control" else "Stable Links joint",
                r,
                "links",
                dim=ctrl["dim"]
                if r["mask"] == "FULL"
                else dimension(old.spec(r["mask"]), p.shape[1]),
            )
        for _, r in b.iterrows():
            oldrow = native[(native.id == i) & (native["mask"] == r["mask"])]
            if len(oldrow):
                for h in ["q", "sil", "c10", "worst", "unjustified", "k"]:
                    np.testing.assert_allclose(oldrow.iloc[0][h], r[h], atol=1e-10)
            add(
                "Номинация",
                r,
                "a18",
                **{
                    h: r[h]
                    for h in [
                        "winner",
                        "blocks",
                        "hyper_exact",
                        "multi_exact",
                        "hyper_either",
                        "multi_either",
                        "failures",
                    ]
                },
            )
        for _, r in audit.iterrows():
            add("Аудит покрытия", r, "a18", blocks=r.blocks, failures=r.failures)
    for name, obj in [("comparison", series), ("overview", short), ("bounds", search)]:
        pd.DataFrame(obj).dropna(axis=1, how="all").to_csv(
            OUT / (name + ".csv"), index=False, na_rep="NA"
        )


if __name__ == "__main__":
    summarize(PILOT)
