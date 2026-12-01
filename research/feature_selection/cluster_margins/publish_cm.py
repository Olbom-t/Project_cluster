"""Publish comparable native proposals, protected decisions and paired replays."""

from experiment import OUT, FILES, IDS, data, old, pd, np, HERE, margins
from itertools import combinations
from zipfile import ZipFile


def read(p):
    return pd.read_csv(p, dtype={"mask": str, "s": str, "parent": str})


def missing_name(mask, names):
    blocks = old.spec(mask)

    def title(group):
        return " + ".join(names[j] for j in range(len(names)) if group >> j & 1)

    omitted = ((1 << len(names)) - 1) ^ sum(blocks)
    return " | ".join(title(b) for b in blocks if b.bit_count() > 1), title(omitted)


def export():
    decisions = []
    natives = []
    screens = []
    interactions = []
    reps = []
    assignments = []
    stabs = []
    bench = read(OUT / "controls.csv")
    for i in FILES:
        path = OUT / str(i)
        f, raw, names, truth = data(i)
        d = len(names)
        n = read(path / "native.csv").fillna({"failed": ""})
        base = n[n.method == "full"].iloc[0]
        selected = n[n.selected].iloc[0]
        labels = read(path / "labels.csv")
        assert (
            len(labels) == len(raw)
            and labels.source_line.is_unique
            and labels[["CM1", "full", "mass", "variance"]].notna().all().all()
        )

        def proposal(r):
            return dict(id=i, **r.to_dict())

        for _, r in n.iterrows():
            rec = proposal(r)
            rec["merge_names"], rec["omitted_names"] = missing_name(r["mask"], names)
            natives.append(rec)
        for method in ("CM1", "mass", "variance"):
            opt = n[n.method.str.split("+", regex=False).apply(lambda x: method in x)]
            passed = opt[opt.accept].sort_values(["dim", "q"])
            win = passed.iloc[0] if len(passed) else base
            decisions.append(
                dict(
                    id=i,
                    method=method,
                    mask=win["mask"],
                    dim=win["dim"],
                    alg=win.alg,
                    k=win.k,
                    q=win.q,
                    c10=win.c10,
                    sil=win.sil,
                    ARI_base=win.ARI_base,
                    truth_ARI=win.truth_ARI,
                    proposals=len(opt),
                    accepted=len(passed),
                    reduced=win["dim"] < d - 1,
                )
            )
        sc = read(path / "screen.csv")
        for _, r in sc.iterrows():
            row = proposal(r)
            row["merge_names"], row["omitted_names"] = missing_name(r["mask"], names)
            screens.append(row)
        first = sc[sc.depth == 1].set_index("mask")
        bits = old.atom(d)
        for a, b in combinations(range(d), 2):
            keys = [
                old.name(tuple(t for t in bits if t not in drop))
                for drop in [{1 << a}, {1 << b}, {1 << a, 1 << b}]
            ]
            rows = first.loc[keys]
            stats = {}
            for metric in ("q95_margin_drop", "lost", "collisions"):
                x, y, both = rows[metric]
                stats.update(
                    {
                        metric + "_a": x,
                        metric + "_b": y,
                        metric + "_both": both,
                        metric + "_interaction": both - x - y,
                    }
                )
            interactions.append(
                dict(id=i, feature_a=names[a], feature_b=names[b], **stats)
            )
        F = old.exact_matrix(raw, bits)
        z = labels.CM1.to_numpy() - 1
        y = labels.full.to_numpy() - 1
        W = (
            old.exact_matrix(raw, old.spec(selected["mask"]))
            if selected["dim"] < d - 1
            else F
        )
        m0 = margins(F, y)
        m = margins(F, z)
        p = margins(W, z)
        core = m0 > 0.02 + 1e-12
        assert np.all((m[core] > 1e-12) & (p[core] > 1e-12))
        assignments.append(
            labels.assign(
                id=i,
                base_margin=np.where(np.isfinite(m0), m0, np.nan),
                full_margin_CM1=np.where(np.isfinite(m), m, np.nan),
                projected_margin_CM1=np.where(np.isfinite(p), p, np.nan),
            )
        )
        del F, W
        for model in ["hyper", "multi"]:
            allrows = []
            for j in range(16 if selected["dim"] < d - 1 else 2):
                v = read(path / f"{model}_{j:02}.csv")
                assert v.selected.sum() == 1
                r = v[v.selected].iloc[0]
                same = r["mask"] == selected["mask"]
                reduced = r["dim"] < d - 1
                allrows.append(
                    dict(
                        id=i,
                        model=model,
                        rep=j,
                        mask=r["mask"],
                        same=same,
                        reduced=reduced,
                        k=r.k,
                        dim=r["dim"],
                        q=r.q,
                        c10=r.c10,
                        ARI=r.outer_ARI,
                        J=r.outer_J,
                        base_ARI=r.outer_base_ARI,
                        base_J=r.outer_base_J,
                        truth_ARI=r.truth_ARI,
                    )
                )
            reps.extend(allrows)
            t = pd.DataFrame(allrows)
            stabs.append(
                dict(
                    id=i,
                    model=model,
                    R=len(t),
                    same=t.same.sum(),
                    reduced=t.reduced.sum(),
                    unique=t["mask"].nunique(),
                    ARI=t.ARI.mean(),
                    base_ARI=t.base_ARI.mean(),
                    J=t.J.mean(),
                    base_J=t.base_J.mean(),
                )
            )
    dec = pd.DataFrame(decisions)
    bench["reduced"] = bench["dim"] < bench.id.map(
        {i: data(i)[1].shape[1] - 1 for i in FILES}
    )
    for idx, row in bench.iterrows():
        if not row["reduced"]:
            baseline = (
                read(OUT / str(row["id"]) / "native.csv")
                .query("method=='full'")
                .iloc[0]
            )
            bench.loc[idx, "sil"] = baseline.sil
            bench.loc[idx, "ARI_base"] = 1.0
    all_dec = pd.concat([dec, bench], ignore_index=True)
    loc = HERE / "tables"
    loc.mkdir(exist_ok=True)
    dictionary = pd.DataFrame(
        [
            (
                "Решения",
                "Итог с разрешённым возвратом полного профиля. mass — слияние двух минимальных средних долей, variance — удаление двух долей с наименьшей дисперсией. Для них также применён общий контроль допустимости.",
            ),
            (
                "Кандидаты",
                "Характеристики каждого предложения после кластеризации всех УИК, включая отклонённые сырые предложения. Доли и TV в единицах 0–1. Q95=q; c10 — доля УИК в группах с верхней границей Q95≤0,10.",
            ),
            (
                "Границы",
                "core — число прежних УИК с полным запасом >0,02. lost — сколько из них получили неположительный или неопределённый запас на новой разметке хотя бы в одной метрике. falsepos/falseneg — уверенность только одной метрики при отсутствии поддержки другой. cross — число защищённых пар, сжатых до 0,02.",
            ),
            (
                "Проверки",
                "failed содержит причины отказа. Q — парная верхняя граница Q95; coverage — абсолютный охват; relative_C — относительный охват; largest/worst_group — крупнейшая/худшая группы; silhouette — силуэт. screened означает ранний отказ, uncertain — неопределённость после NI.",
            ),
            (
                "NI",
                "R повторов на каждую модель при фиксированных нативных параметрах. lowest_lower — наименьшая из четырёх односторонних парных нижних границ. H и M — средние ARI этого кандидата. gain — вспомогательная проверка улучшения в одной из моделей.",
            ),
            (
                "Панель",
                "Потери запаса при исходной разметке на панели, диагностические. interaction=эффект двух исключений минус сумма эффектов каждого исключения для той же метрики.",
            ),
            (
                "Маски",
                "Десятичные числа через точку кодируют блоки в исходном порядке файла. Позиция j имеет бит 2^(j−1); отсутствующие позиции исключены, знаменатель остаётся исходным. Маска 2 означает только вторую позицию.",
            ),
            (
                "Внешние повторы",
                "Каждый раз заново выбираются признаки, алгоритм и k. same — совпадение конкретного состава с нативным; reduced — уменьшение размерности. J — средний скорректированный перестановками Жаккар окружения.",
            ),
            (
                "Назначения",
                "Ключ строки — id и source_line. Пустой запас означает, что он не определён для одиночки. Синтетические файлы имеют ID 101 и 102.",
            ),
        ],
        columns=["Таблица или поле", "Смысл"],
    )
    sheets = {
        "Пояснения": dictionary,
        "Решения": all_dec,
        "Кандидаты": pd.DataFrame(natives),
        "Панель": pd.DataFrame(screens),
        "Одиночные и парные исключения": pd.DataFrame(interactions),
        "Внешние повторы": pd.DataFrame(reps),
        "Устойчивость": pd.DataFrame(stabs),
        "Назначения и запасы": pd.concat(assignments, ignore_index=True),
    }
    assert len(sheets["Назначения и запасы"].query("id<100")) == 20953
    with pd.ExcelWriter(HERE / "CM1.xlsx", engine="xlsxwriter") as w:
        for name, tab in sheets.items():
            tab.to_csv(loc / (name + ".csv"), index=False)
            tab.to_excel(w, sheet_name=name, index=False)
            s = w.sheets[name]
            s.freeze_panes(1, 2)
            s.autofilter(0, 0, len(tab), len(tab.columns) - 1)
            s.set_column(0, len(tab.columns) - 1, 16)
    with ZipFile(HERE / "CM1.xlsx") as z:
        assert z.testzip() is None


if __name__ == "__main__":
    export()
