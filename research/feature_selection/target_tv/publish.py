from run_tv import HERE, DEV, real_dir, read, pd, np, GRID
from pathlib import Path
from scipy.stats import t
from zipfile import ZipFile


def ci(v, alpha=0.05):
    return v.mean() - t.ppf(1 - alpha, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def collect():
    tabs = {}

    def add(key, df):
        tabs.setdefault(key, []).append(df)

    for i in DEV:
        p = HERE / "out" / f"{i:02}"
        base = real_dir(i)
        nat = read(p / "native.csv").iloc[0]
        oldgrid = read(base / f"grid/{i:02}.csv")
        oldgroups = read(base / f"groups/{i:02}.csv")
        oldgrid = oldgrid.merge(
            oldgroups.groupby(["alg", "k"], as_index=False)
            .n.min()
            .rename(columns={"n": "minimum"})
        )
        prev = read(base / f"decisions/{i:02}.csv").query("mode=='default'").iloc[0]
        add("Сетка 12.0-D", oldgrid.assign(file=i))
        lab = read(p / "labels.csv")
        g = read(p / "grid.csv").assign(file=i)
        rr = read(p / "reach.csv")
        b = read(p / "bounds.csv").rename(columns={"k": "K"})
        reach = rr.rename(columns={"k": "K"}).merge(b, on=["K", "level"], how="left")
        for level, ind in reach.groupby("level").groups.items():
            v = reach.loc[ind].sort_values("K")
            lo = v.tree_max.cummax().ffill().fillna(0)
            bl = v.ball.cummax()
            hist = []
            hist_any = []
            for K in v.K:
                og = oldgrid[oldgrid.k <= K]
                h = og[og.minimum >= 12]
                hist.append(h[f"c{level}"].max() if len(h) else 0)
                hist_any.append(og[f"c{level}"].max())
            reach.loc[v.index, "archive_at_least12"] = hist
            reach.loc[v.index, "archive_unrestricted"] = hist_any
            reach.loc[v.index, "tree_at_most"] = lo
            reach.loc[v.index, "ball_at_most"] = bl
            reach.loc[v.index, "achieved"] = np.maximum.reduce([lo, bl, hist])
            reach.loc[v.index, "upper"] = v[["lp_upper", "global_upper"]].min(axis=1)
        assert (reach.achieved <= reach.upper + 1e-9).all()
        add("Достижимость", reach)
        hist_bound = HERE.parent / f"v13/results/bounds/{i:02}.csv"
        if hist_bound.exists():
            add("Прежние границы", read(hist_bound).assign(file=i))
        hist_alt = HERE.parent / f"v13/results/alternatives/{i:02}.csv"
        if hist_alt.exists():
            add("Архивные деревья", read(hist_alt).assign(file=i))
        native_groups = read(p / "groups.csv").assign(file=i)
        ars = []
        rep_grid = []
        raw = []
        gp = []
        group_rows = []
        gt = []
        persons = lab.copy()
        for m in ("hyper", "multi"):
            peer = {mode: [] for mode in ("fixed", "k_only", "joint")}
            for j in range(16):
                stem = f"{m}_{j:02}"
                a = read(p / (stem + ".csv"))
                raw.append(a)
                f = read(p / (stem + "_arms.csv"))
                ars.append(f)
                v = read(p / (stem + "_grid.csv")).assign(file=i, model=m, rep=j)
                rep_grid.append(v)
                gp.append(
                    read(p / (stem + "_group.csv")).assign(file=i, model=m, rep=j)
                )
                arc = read(base / f"outer/{i:02}_{m}_{j:02}.csv")
                add("Архивные повторы", arc.assign(file=i))
                with np.load(p / (stem + "_peer.npz")) as arr:
                    for key in peer:
                        peer[key].append(arr[key])
            for mode, val in peer.items():
                vv = np.stack(val)
                persons[m + "_" + mode + "_J"] = vv.mean(0)
                persons[m + "_" + mode + "_weak_freq"] = (vv < 0.5).mean(0)
        a = pd.concat(raw)
        v = pd.concat(rep_grid)
        groups = pd.concat(gp)
        add("Повторы по режимам", a)
        add("Группы по повторам", groups)
        group_mean = groups.groupby(
            ["file", "model", "mode", "group"], as_index=False
        ).agg(mean_J=("J", "mean"), weak_freq=("J", lambda s: (s < 0.5).mean()))
        add("Устойчивость групп", group_mean.merge(native_groups, on=["file", "group"]))
        add("Группы кандидата", native_groups)
        add("Сетка кандидатов", g)
        add(
            "Фиксированное k",
            v.groupby(["file", "model", "arm", "k"], as_index=False)
            .agg(
                ARI=("ARI", "mean"),
                sd_ARI=("ARI", "std"),
                mean_Q=("q", "mean"),
                mean_C10=("c10", "mean"),
            )
            .merge(
                g[["file", "arm", "k", "q", "c10", "c15", "c20", "worst", "minimum"]],
                on=["file", "arm", "k"],
            ),
        )
        add(
            "Разрешение двух целей",
            pd.concat(ars)
            .groupby(["file", "model", "arm"], as_index=False)
            .agg(
                ARI=("ari", "mean"),
                J=("peer", "mean"),
                weak=("weak", "mean"),
                k=("k", "mean"),
                Q=("q", "mean"),
                C10=("c10", "mean"),
            ),
        )
        add("Решения двух целей", read(p / "native_arms.csv"))
        native_gain = nat.c10 - nat.base_c10
        native_q = nat.base_q - nat.q
        diff_c = native_gain >= 0.05 and native_q >= -0.01
        diff_q = native_q >= 0.01 and native_gain >= -0.02
        comparable = (
            nat.k <= nat.base_k
            or (
                nat.matched_c10 - nat.base_c10 >= 0.05
                and nat.matched_q - nat.base_q <= 0.01
            )
            or (
                nat.base_q - nat.matched_q >= 0.01
                and nat.matched_c10 - nat.base_c10 >= -0.02
            )
        )
        stable = True
        both_c = True
        both_q = True
        for (mode, m), w in a.groupby(["mode", "model"]):
            row = dict(
                file=i,
                mode=mode,
                model=m,
                R=len(w),
                ARI=w.ari.mean(),
                J=w.peer.mean(),
                raw_J=w.raw_J.mean(),
                weak=w.weak.mean(),
                base_ARI=w.base_ari.mean(),
                base_J=w.base_peer.mean(),
                same_k=(w.k == nat.k).mean(),
                same_rule=((w.k == nat.k) & (w.arm == nat.arm)).mean(),
            )
            if mode == "joint":
                dc = w.c10 - w.base_c10
                dq = w.base_q - w.q
                for name, vals in [
                    ("dC", dc),
                    ("gainQ", dq),
                    ("dARI", w.ari - w.base_ari),
                    ("dJ", w.peer - w.base_peer),
                ]:
                    row[name] = vals.mean()
                    row["lower_" + name] = ci(vals, 0.05 / 20)
                stable &= (
                    row["ARI"] >= 0.5
                    and row["lower_dARI"] > -0.02
                    and row["lower_dJ"] > -0.02
                )
                both_c &= (
                    row["dC"] >= 0.05 and row["lower_dC"] > 0 and row["gainQ"] >= -0.01
                )
                both_q &= (
                    row["gainQ"] >= 0.01
                    and row["lower_gainQ"] > 0
                    and row["dC"] >= -0.02
                )
            gt.append(row)
        add("Устойчивость", pd.DataFrame(gt))
        sil_ok = nat.sil - prev.sil >= -0.02
        ok = bool(
            comparable
            and sil_ok
            and stable
            and ((diff_c and both_c) or (diff_q and both_q))
        )
        gate = dict(
            file=i,
            native_C_path=diff_c,
            native_Q_path=diff_q,
            comparable_k=comparable,
            silhouette=sil_ok,
            stability=stable,
            both_models_C=both_c,
            both_models_Q=both_q,
            passed=ok,
        )
        add("Допуск", pd.DataFrame([gate]))
        if ok:
            raise RuntimeError(
                "Confirmed improvement: run the feature stage before publishing."
            )
        persons["primary"] = persons.baseline
        add("Метки и окружение", persons)
        name = (
            pd.read_csv(HERE.parent / "type_definition/SPLIT.csv")
            .set_index("ID")
            .loc[i, "name"]
        )
        final = {
            k: prev[k]
            for k in (
                "alg",
                "k",
                "median",
                "q90",
                "q",
                "c5",
                "c10",
                "c15",
                "c20",
                "sil",
                "big",
                "bigq",
                "worst",
            )
        }
        add(
            "Основное решение",
            pd.DataFrame(
                [dict(file=i, name=name, n=len(lab), source="12.0-D", **final)]
            ),
        )
        add(
            "Кандидат и база",
            pd.DataFrame(
                [
                    dict(
                        nat,
                        name=name,
                        delta_C10=native_gain,
                        gain_Q=native_q,
                        base_alg=prev.alg,
                        delta_sil=nat.sil - prev.sil,
                    )
                ]
            ),
        )
    out = {k: pd.concat(x, ignore_index=True) for k, x in tabs.items()}
    out["Роль координат"] = read(HERE / "axes.csv")
    out["Остаточная группа"] = read(HERE / "balls.csv")
    return out


def publish():
    data = collect()
    order = [
        "Основное решение",
        "Кандидат и база",
        "Допуск",
        "Достижимость",
        "Устойчивость",
        "Фиксированное k",
        "Решения двух целей",
        "Разрешение двух целей",
        "Роль координат",
        "Метки и окружение",
    ]
    dictionary = pd.DataFrame(
        [
            (
                "Основное решение",
                "Метки и показатели после шлюза. Кандидаты и результаты отдельных экстремумов представлены на других листах.",
            ),
            (
                "Cτ",
                "Доля УИК в группах с верхней оценкой внутригруппового Q95 полного TV ≤τ. Все числа в долях единицы.",
            ),
            (
                "q, worst, bigq, minimum",
                "Q95 всех внутригрупповых пар, максимальный групповой Q95, Q95 самой большой группы и минимальный размер группы.",
            ),
            (
                "Достижимость",
                "K — бюджет. tree_max — точный максимум в дереве при ровно K, пропуск — недостижимое K. tree_at_most, ball_at_most, archive_at_least12 и achieved — найденные нижние пределы при числе групп ≤K и размере ≥12. upper — верхний предел для любых таких разбиений.",
            ),
            (
                "Устойчивость",
                "fixed — исходная цель и k, k_only — перевыбор k, joint — полный повтор. base_J и base_ARI здесь всегда для полного повтора 12.0-D. Остальные архивные режимы — на листе архивных повторов. lower — односторонняя парная граница по 16 моделированиям.",
            ),
            (
                "Метки и окружение",
                "Идентификатор file+source_line. primary — единственная основная метка. candidate и baseline служат сравнению. В суффиксах J — скорректированный Жаккар по 16 повторам; weak_freq — доля значений <0,50.",
            ),
            (
                "Роль координат",
                "tree_splits — число разрезов по координате в полном дереве, candidate_splits — в принятом для проверки срезе. Это диагностический счётчик, не допуск исключения.",
            ),
            (
                "Парные эффекты",
                "dC = C10 кандидата минус архивный; gainQ = Q95 архивный минус кандидат; положительное значение указывает на улучшение.",
            ),
            (
                "Архивные деревья",
                "Доступные прежние расчёты на совпадающих ID. Их k, минимальные размеры и неопределённость могут различаться. H и M в нативной сетке 12.0-D — архивная пилотная оценка; полные повторы приведены отдельно.",
            ),
        ],
        columns=["поле", "определение"],
    )
    tables = {"Как читать": dictionary, **{k: data[k] for k in order}, **data}
    dest = HERE / "tables"
    dest.mkdir(exist_ok=True)
    with pd.ExcelWriter(HERE / "TV1.xlsx", engine="xlsxwriter") as writer:
        for name, f in tables.items():
            f.to_csv(dest / (name + ".csv"), index=False)
            f.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes(1, 2)
            sheet.autofilter(0, 0, len(f), len(f.columns) - 1)
            sheet.set_column(0, len(f.columns) - 1, 17)
            if name == "Как читать":
                sheet.set_column(1, 1, 100)
    with ZipFile(HERE / "TV1.xlsx") as z:
        assert z.testzip() is None
    assert (
        len(tables["Метки и окружение"]) == 20953
        and len(tables["Повторы по режимам"]) == 960
    )


if __name__ == "__main__":
    publish()
