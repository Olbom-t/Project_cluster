from experiment import HERE, DEV, old, np, pd, read, real_dir
from scipy.stats import t
from zipfile import ZipFile
from ast import literal_eval


def collect(name):
    return pd.concat(
        [read(HERE / "results" / f"{i:02}" / name) for i in DEV], ignore_index=True
    )


def lower(v):
    return v.mean() - t.ppf(1 - 0.05 / 60, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def main():
    native = collect("native.csv")
    keys = ["file", "model", "rep", "mode"]

    def factorial(rows):
        out = None
        for metric in ("q", "c10", "sil", "worst", "k", "ARI", "J", "weak"):
            if metric not in rows:
                continue
            w = rows.pivot(index=keys, columns="arm", values=metric)
            part = pd.DataFrame(
                {
                    metric + "_B_A": w.B - w.A,
                    metric + "_C_A": w.C - w.A,
                    metric + "_D_A": w.D - w.A,
                    metric + "_D_C": w.D - w.C,
                    metric + "_D_B": w.D - w.B,
                    metric + "_I": (w.D - w.C) - (w.B - w.A),
                }
            )
            out = part if out is None else out.join(part)
        return out.reset_index()

    outer = []
    labels = []
    groups = collect("groups.csv")
    pair = collect("pair.csv")
    screen = collect("screen.csv")
    hist = HERE.parent / "v12_feature_trials/results/effects"
    archives = []
    records = []
    intervals = []
    wins = {}
    stability = []
    interaction = []
    split = pd.read_csv(HERE.parent / "type_definition/SPLIT.csv").set_index("ID")
    for i in DEV:
        folder = HERE / "results" / f"{i:02}"
        N = native.query("file==@i and mode=='adaptive'").set_index("arm")
        a = N.loc["A"]
        R = 16 if N.qualifies.any() else 4
        file_outer = []
        for m in ["hyper", "multi"]:
            for j in range(R):
                tab = read(folder / f"{m}_{j:02}.csv")
                assert len(tab) == 8
                arc = read(real_dir(i) / f"outer/{i:02}_{m}_{j:02}.csv").set_index(
                    "mode"
                )
                for mode, sm in [("fixed", "fixed"), ("adaptive", "joint")]:
                    chk = tab[(tab["mode"] == mode) & (tab.arm == "A")].iloc[0]
                    assert np.allclose(
                        [chk.ARI, chk.J],
                        [arc.loc[sm].ari, arc.loc[sm].peer],
                        atol=1e-10,
                    )
                file_outer.append(tab)
        ff = pd.concat(file_outer)
        outer.append(ff)
        for (m, mode, arm), z in ff.groupby(["model", "mode", "arm"]):
            stability.append(
                dict(
                    file=i,
                    model=m,
                    mode=mode,
                    arm=arm,
                    R=len(z),
                    **{
                        k: z[k].mean()
                        for k in (
                            "ARI",
                            "J",
                            "weak",
                            "groupJ",
                            "same_mask",
                            "k",
                            "q",
                            "c10",
                        )
                    },
                    same_k=(
                        z.k
                        == native.query("file==@i and mode==@mode and arm==@arm")
                        .iloc[0]
                        .k
                    ).mean(),
                )
            )
        effects = factorial(ff)
        for (m, mode), v in effects.groupby(["model", "mode"]):
            for k in ("q", "c10", "sil", "ARI", "J"):
                z = v[k + "_I"]
                err = t.ppf(0.975, len(z) - 1) * z.std() / np.sqrt(len(z))
                interaction.append(
                    dict(
                        file=i,
                        model=m,
                        mode=mode,
                        metric=k,
                        R=len(z),
                        mean=z.mean(),
                        low=z.mean() - err,
                        high=z.mean() + err,
                    )
                )
        winners = []
        for arm in "BCD":
            r = N.loc[arm]
            nativeC = r.c10 - a.c10 >= 0.05 - 1e-12 and r.q - a.q <= 0.01 + 1e-12
            nativeQ = a.q - r.q >= 0.01 - 1e-12 and r.c10 - a.c10 >= -0.02 - 1e-12
            pathC = nativeC
            pathQ = nativeQ
            stable = True
            for m in ("hyper", "multi"):
                z = ff[(ff["mode"] == "adaptive") & (ff.model == m)]
                ref = z[z.arm == "A"].set_index("rep")
                q = z[z.arm == arm].set_index("rep")
                dC = q.c10 - ref.c10
                dQ = ref.q - q.q
                dARI = q.ARI - ref.ARI
                dJ = q.J - ref.J
                pc = dC.mean() >= 0.05 and lower(dC) > 0 and dQ.mean() >= -0.01
                pq = dQ.mean() >= 0.01 and lower(dQ) > 0 and dC.mean() >= -0.02
                st = q.ARI.mean() >= 0.5 and lower(dARI) > -0.02 and lower(dJ) > -0.02
                pathC &= pc
                pathQ &= pq
                stable &= st
                intervals.append(
                    dict(
                        file=i,
                        model=m,
                        arm=arm,
                        R=R,
                        mean_C_gain=dC.mean(),
                        lower_C=lower(dC),
                        mean_Q_gain=dQ.mean(),
                        lower_Q=lower(dQ),
                        ARI=q.ARI.mean(),
                        lower_dARI=lower(dARI),
                        J=q.J.mean(),
                        lower_dJ=lower(dJ),
                        pathC=pc,
                        pathQ=pq,
                        stable=st,
                    )
                )
            reduction_shape = (
                r.c10 >= 0.90 - 1e-12
                and bool(r["shape"])
                and r.upper_dQ <= old.v.eps(a.q) + 1e-12
            )
            if arm != "B" and reduction_shape and r.residue:
                raise RuntimeError(
                    "Run the separate fixed-structure 12.0-D NI confirmation before adopting a reduction."
                )
            ok = bool(R == 16 and r.qualifies and stable and (pathC or pathQ))
            if ok:
                winners.append(arm)
            records.append(
                dict(
                    file=i,
                    arm=arm,
                    R=R,
                    native_C=nativeC,
                    native_Q=nativeQ,
                    shape=r["shape"],
                    residue=r.residue,
                    absolute_C10=r.c10 >= 0.9 - 1e-12,
                    reduction_shape=reduction_shape if arm != "B" else None,
                    native_gate=r.qualifies,
                    stability=stable,
                    consistent_C=pathC,
                    consistent_Q=pathQ,
                    confirmed=ok,
                )
            )
        wins[i] = winners[0] if winners else "A"
        l = read(folder / "labels.csv").assign(file=i)
        l["primary"] = l["adaptive_" + wins[i]]
        labels.append(l)
        archives.append(read(hist / f"{i:02}.csv"))
    outer = pd.concat(outer, ignore_index=True)
    fac = factorial(native)
    unc = pd.DataFrame(intervals)
    gate = pd.DataFrame(records)
    selected = screen[screen.selected].merge(
        pair.query("op=='omit_ab'")[["file", "a", "b"]], on="file"
    )
    native["campaign"] = native.file.map(split.name)
    native["main_arm"] = native.file.map(wins)
    names = {}
    for i in DEV:
        from td1_runs import src

        names[i] = src(i)[2]
    screen["features"] = [
        " | ".join(names[i][int(n) - 1] for n in str(cols).split(","))
        for i, cols in zip(screen.file, screen.cols)
    ]
    archive = pd.concat(archives, ignore_index=True)
    # A missing full-data after-effect is kept empty when the position was outside the nominated pair.
    individuals = screen.loc[
        screen.op == "omit", ["file", "features", "mask", "pre_q", "post_q", "I_q"]
    ].rename(columns={s: "panel_" + s for s in ["pre_q", "post_q", "I_q"]})
    individuals = individuals.merge(
        archive[archive.operation == "omit_one"][
            ["file", "features", "delta_Q", "delta_C", "delta_sil", "ARI_base"]
        ],
        on=["file", "features"],
        validate="one_to_one",
    )
    individuals = individuals.merge(
        pair[pair.op.isin(["omit_a", "omit_b"])][
            ["file", "mask", "post_q", "post_c10", "post_sil", "I_q"]
        ],
        on=["file", "mask"],
        how="left",
        validate="one_to_one",
    )
    assert len(individuals) == 90 and individuals.post_q.notna().sum() == 20
    individuals["main_arm"] = individuals.file.map(wins)
    all_labels = pd.concat(labels)
    assert (
        len(all_labels) == 20953
        and not all_labels.duplicated(["file", "source_line"]).any()
        and all_labels.primary.notna().all()
    )
    ops = []
    for r in native.itertuples():
        if r.arm not in "BD":
            continue
        tried = literal_eval(r.proposals)
        for k in ["move", "moves", "swap", "merge", "split", "split_merge"]:
            ops.append(
                dict(
                    file=r.file,
                    mode=r.mode,
                    arm=r.arm,
                    operation=k,
                    tried=tried.get(k, 0),
                    accepted=str(r.path).split("/").count(k),
                )
            )
    doc = pd.DataFrame(
        [
            (
                "A, B, C, D",
                "A — полная 12.0-D. B — A с локальными шагами. C — структура 12.0-D на общей для C/D номинированной маске. D — C с локальными шагами. Основная разметка в primary.",
            ),
            (
                "fixed / adaptive",
                "Общие нативные базовые параметры и фиксированная маска / повтор штатного выбора структуры и номинации. В локальных вариантах k может уменьшиться.",
            ),
            (
                "q, c10",
                "Квантиль 95% всех внутригрупповых пар и доля УИК в группах с защищённой верхней границей Q95≤0,10. Все расстояния и силуэты рассчитаны по полному TV.",
            ),
            (
                "I, nonadd",
                "I=(D−C)−(B−A). nonadd — эффект удаления пары минус эффекты двух одиночных удалений на том же файле. Для Q отрицательное изменение благоприятно.",
            ),
            (
                "loss / rec",
                "Максимальная потеря исходного парного TV и максимальная ошибка восстановления именованных долей в TV по 4 блокам.",
            ),
            (
                "J / weak",
                "Средний скорректированный перестановками Жаккар окружения и доля УИК с этим Жаккаром <0,50. groupJ относится к соответствию групп.",
            ),
            (
                "Маски",
                "Число — битовая маска блока в исходном порядке столбцов, точка разделяет блоки. Пара в одном блоке агрегирована, отсутствующие позиции исключены, знаменатель исходный.",
            ),
            (
                "Масштаб",
                "Доли и TV на шкале 0–1. Факторы на панели и их взаимодействия диагностические. 4 повтора на модель у нативно отклонённых файлов, 16 для допуска.",
            ),
        ],
        columns=["Обозначение", "Значение"],
    )
    tables = {
        "Описание": doc,
        "Четыре варианта": native,
        "Эффекты": fac,
        "Допуск": gate,
        "Подтверждение": unc,
        "Номинанты": selected,
        "Эффекты пары на всех УИК": pair,
        "Индивидуальные эффекты": individuals,
        "Признаки на панели": screen,
        "Прежние эффекты на всех УИК": archive,
        "Устойчивость": pd.DataFrame(stability),
        "Интервалы взаимодействия": pd.DataFrame(interaction),
        "Повторы": outer,
        "Группы": groups,
        "Концентрация": collect("concentration.csv"),
        "Локальные операции": pd.DataFrame(ops),
        "Метки УИК": all_labels,
    }
    dest = HERE / "tables"
    dest.mkdir(exist_ok=True)
    with pd.ExcelWriter(HERE / "LF1.xlsx", engine="xlsxwriter") as w:
        for name, tab in tables.items():
            tab.to_csv(dest / (name + ".csv"), index=False)
            tab.to_excel(w, sheet_name=name, index=False)
            sh = w.sheets[name]
            sh.freeze_panes(1, 2)
            sh.autofilter(0, 0, len(tab), len(tab.columns) - 1)
            sh.set_column(0, len(tab.columns) - 1, 16)
    with ZipFile(HERE / "LF1.xlsx") as z:
        assert z.testzip() is None


if __name__ == "__main__":
    main()
