from study_cm import HERE, AREA, OUT, cm, FILES, pd, np, old, data, family_size
from scipy.stats import t
from math import comb
from history import stirling
from zipfile import ZipFile


def read(path):
    return pd.read_csv(path, dtype={"mask": str, "parent": str})


def lower(v):
    return v.mean() - t.ppf(1 - 0.05 / 48, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def titles(s, names):
    blocks = old.spec(s)

    def title(b):
        return " + ".join(names[j] for j in range(len(names)) if b >> j & 1)

    return " | ".join(title(b) for b in blocks), title(
        ((1 << len(names)) - 1) ^ sum(blocks)
    )


def main():
    summary = []
    sheets = []
    coverage = []
    front = []
    outer = []
    validation = []
    labelsets = []
    positions = []
    for i in FILES:
        path = OUT / str(i)
        f, c, names, truth = data(i)
        d = len(names)
        for j, name in enumerate(names):
            positions.append(dict(id=i, position=j + 1, bit=1 << j, name=name))
        cov = read(path / "coverage.csv")
        front.append(cov.assign(id=i))
        n = read(path / "native.csv")
        base = n[n.test == "baseline"].iloc[0]
        win = n[n.chosen].iloc[0]
        realwin = win["mask"] != base["mask"]
        R = 16 if realwin else 2
        full_ok = realwin
        via_q = bool(win.get("qpath", False))
        via_c = bool(win.get("cpath", False))
        native_masks = set(n[n.accepted & (n.test != "baseline")]["mask"])
        for m in ["hyper", "multi"]:
            reps = []
            for j in range(R):
                tab = read(path / f"{m}_{j:02}.csv")
                rb = tab[tab.test == "baseline"].iloc[0]
                r = tab[tab.chosen].iloc[0]
                r_alt = set(tab[tab.accepted & (tab.test != "baseline")]["mask"])
                reps.append(
                    dict(
                        id=i,
                        model=m,
                        rep=j,
                        mask=r["mask"],
                        dim=r["dim"],
                        q=r.q,
                        c10=r.c10,
                        same=r["mask"] == win["mask"],
                        reduced=r["dim"] < d - 1,
                        ARI=r.ARI,
                        J=r.J,
                        base_ARI=r.base_ARI,
                        base_J=r.base_J,
                        gain_Q=rb.q - r.q,
                        gain_C=r.c10 - rb.c10,
                        delta_ARI=r.ARI - r.base_ARI,
                        delta_J=r.J - r.base_J,
                        same_alt_set=(r_alt == native_masks),
                    )
                )
            outer.extend(reps)
            z = pd.DataFrame(reps)
            stable = lower(z.delta_ARI) > -0.02 and lower(z.delta_J) > -0.02
            pathq = (
                z.gain_Q.mean() >= 0.01
                and lower(z.gain_Q) > 0
                and z.gain_C.mean() >= -0.02
            )
            pathc = (
                z.gain_C.mean() >= 0.05
                and lower(z.gain_C) > 0
                and z.gain_Q.mean() >= -0.01
            )
            if win.absolute:
                full_ok &= stable and z.reduced.mean() >= 0.90
            else:
                full_ok &= stable and z.ARI.mean() >= 0.5
            via_q &= pathq
            via_c &= pathc
            validation.append(
                dict(
                    id=i,
                    model=m,
                    R=R,
                    selected_same=z.same.sum(),
                    selected_reduced=z.reduced.sum(),
                    ARI=z.ARI.mean(),
                    J=z.J.mean(),
                    delta_ARI_lower=lower(z.delta_ARI),
                    delta_J_lower=lower(z.delta_J),
                    gain_Q=z.gain_Q.mean(),
                    gain_Q_lower=lower(z.gain_Q),
                    gain_C=z.gain_C.mean(),
                    gain_C_lower=lower(z.gain_C),
                    same_alt_set=z.same_alt_set.sum(),
                )
            )
        ok = bool(full_ok and (win.absolute or via_q or via_c))
        chosen = win if ok else base
        for record in n.to_dict("records"):
            s = record["mask"]
            record["blocks"], record["omitted"] = titles(s, names)
            record["primary"] = s == chosen["mask"]
            sheets.append(record)
        for lev in range(1, d - 1):
            total = stirling(d, lev + 1) + sum(
                comb(d, h) * stirling(h, lev) for h in range(lev, d)
            )
            v = cov[cov.dim == lev]
            counts = v.status.value_counts()
            coverage.append(
                dict(
                    id=i,
                    dimension=lev,
                    family=total,
                    bank=len(v),
                    outside_bank=total - len(v),
                    **counts.to_dict(),
                )
            )
        counts = cov.status.value_counts()
        summary.append(
            dict(
                id=i,
                n=len(f),
                d=d,
                family=family_size(d),
                bank=len(cov),
                witness=counts.get("witness", 0),
                descendant=counts.get("descendant", 0),
                fitted=counts.get("fitted", 0),
                budget=counts.get("budget", 0),
                outside_bank=family_size(d) - len(cov),
                complete=(len(cov) == family_size(d) and "budget" not in counts),
                inner_ok=len(native_masks),
                indeterminate=n.test.eq("uncertain").sum(),
                dim=chosen["dim"],
                primary_mask=chosen["mask"],
                k=chosen.k,
                q=chosen.q,
                c10=chosen.c10,
                alg=chosen.alg,
                accepted=ok,
                absolute=chosen.absolute,
                realized_rescues=n.get("rescued", pd.Series(dtype=float)).sum(),
            )
        )
        labels = read(path / "labels.csv")
        labels["primary"] = labels.provisional if ok else labels.full
        assert (
            np.array_equal(f.source_line, labels.source_line)
            and labels.primary.notna().all()
        )
        labelsets.append(labels.assign(id=i))
    desc = pd.DataFrame(
        [
            (
                "Сводка",
                "Все сырые TV и доли на шкале 0–1. complete означает классификацию каждого состава по правилам исследования, включая возможный неопределённый NI.",
            ),
            (
                "Покрытие",
                "Банк перечислен целиком. witness — предъявленная пара, descendant — унаследованная пара, fitted — проверена собственная структура, budget — полный вердикт отсутствует. outside_bank — область без прямого перебора.",
            ),
            (
                "Составы",
                "Десятичные маски блоков разделены точками, бит 2^(j−1) кодирует исходную позицию j. Отсутствие бита означает исключение. Имена для всех позиций даны отдельно.",
            ),
            (
                "Качество",
                "absolute — C10≥0,90; qpath и cpath — наблюдаемые практические выигрыши. Даже при таком выигрыше действуют все остальные ограничения.",
            ),
            (
                "Назначения",
                "old_bad — число спорных назначений по CM1; rescued — сколько получили дополнительное обоснование. failed — условия отказа. Модельный тест пропускается при заведомом отказе по форме.",
            ),
            (
                "NI",
                "R — повторы на каждую модель при фиксированных нативных настройках. lower — наименьшая из 4 нижних парных границ, неопределённость после 96 повторов остаётся отдельным исходом.",
            ),
            (
                "Условная достаточность",
                "Дополнительная диагностика кандидатов, проваливших только quality_path. accepted на этом листе означает исключительно успешный NI и его точечные условия; она не даёт основную метку.",
            ),
            (
                "Взаимодействия CM1",
                "Переиспользованы панельные измерения на реальных файлах CM1. a и b — одиночные исключения, both — совместное, interaction — совместный эффект минус сумма одиночных. Это диагностика, которая не участвует в отсечении.",
            ),
            (
                "Внешняя оценка",
                "Повторы заново выбирают признаки и структуру. При R=2 оценки только диагностические. primary — итоговая метка в файле. Синтетические проверки имеют ID 201 и 202.",
            ),
        ],
        columns=["Поле", "Смысл"],
    )
    bench = read(OUT / "benchmarks.csv")
    s = pd.DataFrame(summary)
    for r in summary:
        bench = pd.concat(
            [
                bench,
                pd.DataFrame(
                    [
                        dict(
                            id=r["id"],
                            method="CM1.1-D",
                            mask=r["primary_mask"],
                            dim=r["dim"],
                            k=r["k"],
                            alg=r["alg"],
                            q=r["q"],
                            c10=r["c10"],
                        )
                    ]
                ),
            ],
            ignore_index=True,
        )
    interactions = read(
        AREA / "cluster_margins/tables/Одиночные и парные исключения.csv"
    ).query("id<100")
    conditional = read(OUT / "conditional.csv")
    classes = []
    for i, group in conditional.groupby("id"):
        original = group[(group.tag == "native") & group.accepted]
        if original.empty:
            continue
        smallest = original.dim.min()
        for mask in sorted(original.loc[original.dim == smallest, "mask"]):
            on = group[(group["mask"] == mask) & group.accepted]
            details = titles(mask, data(i)[2])
            classes.append(
                dict(
                    id=i,
                    mask=mask,
                    dim=smallest,
                    blocks=details[0],
                    omitted=details[1],
                    repeats_H=on.tag.str.startswith("hyper").sum(),
                    repeats_M=on.tag.str.startswith("multi").sum(),
                )
            )
    tabs = {
        "Пояснения": desc,
        "Сводка": s,
        "Минимальные альтернативы": pd.DataFrame(classes),
        "Взаимодействия CM1": interactions,
        "Сравнение": bench,
        "Качество составов": pd.DataFrame(sheets),
        "Покрытие": pd.DataFrame(coverage).fillna(0),
        "Все составы банка": pd.concat(front),
        "Позиции": pd.DataFrame(positions),
        "Условная достаточность": conditional,
        "Внешняя оценка": pd.DataFrame(validation),
        "Повторы": pd.DataFrame(outer),
        "Метки": pd.concat(labelsets),
    }
    store = HERE / "tables"
    store.mkdir(exist_ok=True)
    with pd.ExcelWriter(HERE / "CM1_1.xlsx", engine="xlsxwriter") as w:
        for name, tab in tabs.items():
            tab.to_csv(store / (name + ".csv"), index=False)
            tab.to_excel(w, sheet_name=name, index=False)
            sh = w.sheets[name]
            sh.freeze_panes(1, 2)
            sh.autofilter(0, 0, len(tab), len(tab.columns) - 1)
            sh.set_column(0, len(tab.columns) - 1, 16)
    with ZipFile(HERE / "CM1_1.xlsx") as z:
        assert z.testzip() is None


if __name__ == "__main__":
    main()
