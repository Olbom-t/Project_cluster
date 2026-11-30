from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import beta, t
from zipfile import ZipFile

R = Path(__file__).resolve().parent


def ci(x, alpha=0.05, one=False):
    x = x.dropna()
    if len(x) < 2:
        return [np.nan] * 3
    m = x.mean()
    e = t.ppf(1 - alpha / (1 if one else 2), len(x) - 1) * x.std() / np.sqrt(len(x))
    return m, m - e, m + e


def gather(folder):
    return pd.concat(
        [
            pd.read_csv(f, dtype={"mask": str})
            for f in sorted((R / folder).glob("*.csv"))
        ],
        ignore_index=True,
    )


def md(g, cols, labels):
    def fmt(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, (float, np.floating)):
            return f"{x:.3f}".replace(".", ",")
        return str(x)

    return "\n".join(
        ["|" + "|".join(labels) + "|", "|" + "|".join(["---"] * len(cols)) + "|"]
        + [
            "|" + "|".join(map(fmt, line)) + "|"
            for line in g[cols].itertuples(index=False, name=None)
        ]
    )


def publish():
    frames = []
    summary = []
    gates = []
    label_tables = []
    for raw, lab, stage in [
        ("raw", "labels", "основная"),
        ("raw_alt", "labels_alt", "дополнительная"),
    ]:
        data = gather(raw)
        base = data.query("method=='full'")[["sc", "n", "rep", "mode", "ARI", "J"]]
        d = data.merge(
            base,
            on=["sc", "n", "rep", "mode"],
            suffixes=("", "_base"),
            validate="many_to_one",
        )
        d["delta"] = d.ARI - d.ARI_base
        d["delta_J"] = d.J - d.J_base
        d["stage"] = stage
        frames.append(d)
        labs = []
        for f in sorted((R / lab).glob("*.csv")):
            sc, n, j = map(int, f.stem.split("_"))
            y = pd.read_csv(f)
            assert (
                y.row.tolist() == list(range(1, n + 1))
                and y.primary.notna().all()
                and len(y) == n
            )
            labs.append(y.assign(sc=sc, n=n, rep=j))
        assert len(labs) == 288
        label_tables.append(pd.concat(labs))
        for (method, sc, n, mode), v in d.groupby(["method", "sc", "n", "mode"]):
            assert len(v) == 32
            primary = sc in (3, 5) and n == 100
            gain, lo, hi = ci(v.delta, 0.05 / 4 if primary else 0.05)
            useful = (
                v.reduced & ((v["mask"] == "1.2") | (v.delta >= 0.02))
                if sc in (3, 5)
                else pd.Series(False, index=v.index)
            )
            stab = v.loc[useful, "same"].mean() if useful.any() else np.nan
            r = dict(
                stage=stage,
                method=method,
                sc=sc,
                n=n,
                mode=mode,
                files=len(v),
                reduced=int(v.reduced.sum()),
                support=int(v.support.sum()) if v.support.notna().all() else np.nan,
                exact=int((v["mask"] == "1.2").sum()) if sc in (3, 5) else np.nan,
                useful=int(useful.sum()) if sc in (3, 5) else np.nan,
                repeat_useful=stab,
                repeat_mask=v.same.mean(),
                repeat_hyper=v.sameH.mean(),
                repeat_model=v.same_model.mean(),
                ARI=v.ARI.mean(),
                delta=gain,
                low=lo,
                high=hi,
                J=v.J.mean(),
                delta_J=v.delta_J.mean(),
                mixture_ARI=v.mix_ARI.mean(),
                mixture_J=v.mix_J.mean(),
                maxloss=v.loss.max(),
                avg_loss=v.loss.mean(),
                **{k: v[k].mean() for k in ["q", "c5", "c10", "c15", "c20"]},
            )
            summary.append(r)
            if method not in ("MV1", "Rotated", "Single", "GaussianNull"):
                continue

            def gate(name, estimate, limit, ok):
                gates.append(
                    dict(
                        method=method,
                        sc=sc,
                        n=n,
                        mode=mode,
                        criterion=name,
                        estimate=estimate,
                        bound=limit,
                        passed=bool(ok),
                    )
                )

            if sc in (3, 5):
                if n == 100:
                    gate("Парное преимущество ARI", gain, lo, gain >= 0.02 and lo > 0)
                    if mode == "auto":
                        gate(
                            "Доля полезных сокращений",
                            useful.mean(),
                            0.50,
                            useful.mean() >= 0.5,
                        )
                        gate("Повтор полезного состава", stab, 0.75, stab >= 0.75)
                else:
                    gate("Знак среднего эффекта при n=400", gain, 0, gain > 0)
            elif mode == "auto":
                if sc == 14:
                    h = int(v.support.sum())
                    upper = beta.ppf(0.95, h + 1, 32 - h) if h < 32 else 1.0
                    gate("Ложное разделение градиента", h / 32, upper, upper <= 0.10)
                else:
                    for k in ("delta", "delta_J"):
                        mu, ll, _ = ci(v[k], one=True)
                        gate("Сохранность " + k, mu, ll, ll >= -0.02)
    s = pd.DataFrame(summary)
    g = pd.DataFrame(gates)
    files = pd.concat(frames)
    ab = pd.read_csv(R / "ablations.csv")
    abmean = ab.groupby(["n", "sc", "panel", "view"], as_index=False).mean(
        numeric_only=True
    )
    mech = pd.read_csv(R / "mechanism.csv")
    mm = mech.groupby(["method", "sc", "n"], as_index=False).agg(
        pair=("signal_nominated", "sum"),
        both=("abs_corr", "count"),
        corr=("abs_corr", "mean"),
        score=("test", "mean"),
        pair_score=("predefined_pair_score", "mean"),
        fixed_original=("fixed_original", "sum"),
        fixed_rotated=("fixed_rotated", "sum"),
    )
    past = pd.read_csv(R / "previous.csv")
    paired = pd.concat(
        [past, files.query("stage=='основная' and mode=='auto' and n==100 and rep<4")],
        ignore_index=True,
    )
    pastsum = paired.groupby(["sc", "method"], as_index=False).agg(
        files=("rep", "count"),
        ARI=("ARI", "mean"),
        reduced=("reduced", "sum"),
        J=("J", "mean"),
        q=("q", "mean"),
        c10=("c10", "mean"),
    )
    sheets = {
        "Сводка": s,
        "Условия перехода": g,
        "Решения по файлам": files,
        "Причины отказа TD1": abmean,
        "Повторы TD1": ab,
        "Механизм ошибок": mm,
        "Проверка контраста": mech,
        "Контроль методов": pastsum,
        "Архивные методы заново": past,
        "Метки основной серии": label_tables[0],
        "Метки альтернативы": label_tables[1],
    }
    with pd.ExcelWriter(R / "MV1.xlsx", engine="xlsxwriter") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
            sh = w.sheets[name]
            sh.freeze_panes(1, 2)
            sh.autofilter(0, 0, len(df), len(df.columns) - 1)
            sh.set_column(0, len(df.columns) - 1, 17)
    for name, df in [("summary", s), ("gate", g), ("control", pastsum)]:
        df.to_csv(R / (name + ".csv"), index=False)
    assert not g.groupby("method").passed.all().any()
    sections = [
        "# Многомерное определение электоральных типов. MV1",
        "**Полезное сокращение в двух условиях OL1 воспроизводится при подстановке известного состава. Основной многомерный селектор его автоматически не подтвердил.** Наличие нескольких компонент смеси часто отражало корреляцию контрастов внутри непрерывного распределения. Проверочный шлюз закрыт. Десять разработческих реальных кампаний и десять резервных в этом эксперименте не пересчитывались. Основная и контрольная методика — 12.0-D.",
        "## Почему TD1 пропустил структуру",
        "Сопоставлены три вложенных размера панели на тех же семенах, что и основная серия TD1. Для каждого измерения менялись только доступные счётчики, размер панели или поправка. Числа в таблице — частоты успешного корневого теста на 32 файлах; «без поправки» — диагностический минимум p по осям. Столбец ARI порога оценивает заведомо известную информативную ось и границу и не участвует в отборе.",
        md(
            abmean.query("panel=='fold'"),
            [
                "sc",
                "n",
                "m",
                "view",
                "raw",
                "axes_only",
                "root",
                "effect",
                "oracle_mid_ARI",
            ],
            [
                "OL1",
                "УИК",
                "УИК обучения",
                "Данные",
                "Без поправки",
                "За оси",
                "Корень TD1",
                "Разность средних / SD внутри",
                "ARI порога",
            ],
        ),
        "В условии 3 (N≈60 бюллетеней, разность типов по одной доле 12 п. п.) латентные интервалы этой доли раздельны. При конечных счётчиках распределения перекрываются. В условии 5 (N≈800, разность 4 п. п.) латентный сдвиг меньше полной ширины равномерного внутритипового разброса 5,2 п. п. Сумма двух равномерных компонент имеет перекрывающуюся центральную область; различимость известных типов не требует двух отчётливых мод. В обоих случаях соседний блок имеет независимое колебание до ±12 п. п. Оно ухудшает полную TV-кластеризацию, но в контрасте первых двух позиций этот блок вовсе отсутствует. Значит, выбор проекций TD1 уже включал информативную ось. Главная проблема — требование видимой мультимодальности при данных измерениях.",
        md(
            abmean.query("view=='full'"),
            ["sc", "n", "panel", "m", "true_axis_raw", "single_root", "root"],
            [
                "OL1",
                "УИК",
                "Панель",
                "Размер",
                "Истинная ось без поправки",
                "Одиночные доли, строгий порог",
                "Все оси, строгий порог",
            ],
        ),
        "Поправки и деление бюллетеней дополнительно снижают мощность. В исходном TD1 корень обучался на целых счётчиках; половины использовались при проверке назначений. Поэтому деление не могло быть причиной отказа самого корня. Увеличение глубины дерева не меняет исход уже отвергнутого первого разреза. Для сравнения размера использованы одни и те же реализации, поэтому частоты по строкам нельзя складывать.",
        "## Что выбрал новый критерий",
        "Проверено 288 свежих файлов основной серии и 288 иных файлов диагностической серии. OL1 3 и 5 — основные условия, 0 — слабый сигнал, 10 — редкие подтипы, 11 — пересечение двух сигналов, 13 — вложенные подтипы, 14 — непрерывный градиент. Оба первичных режима выбора состава используют подтверждающую треть УИК. Для оценки их практической пользы состав передаётся в штатный кластеризатор. В таблице «смесь ARI» рассчитан только при подтверждении смеси; ΔARI относится ко всем файлам и основным описательным меткам. В каждой строке 32 файла.",
        md(
            s.query("method=='MV1' and sc in (3,5)"),
            [
                "sc",
                "n",
                "mode",
                "support",
                "exact",
                "useful",
                "ARI",
                "delta",
                "low",
                "high",
                "mixture_ARI",
            ],
            [
                "OL1",
                "УИК",
                "Режим",
                "Смесь подтверждена",
                "Состав {1,2}",
                "Полезных сокращений",
                "Основной ARI",
                "ΔARI",
                "Нижняя",
                "Верхняя",
                "Смесь ARI",
            ],
        ),
        "Во всех первичных сравнениях основные метки совпали с полной базой на каждом файле. Нулевой разброс даёт вырожденный t-интервал и не исключает редкого изменения на новых данных. Вероятность повторного выбора полезного сокращения при нулевом числе таких сокращений неопределима. Совпадение полного состава не доказывает воспроизводимости направлений или k смеси.",
        md(
            s.query("stage=='основная' and method=='OL1_locked'"),
            ["sc", "n", "mode", "delta", "low", "high", "avg_loss"],
            [
                "Контроль OL1",
                "УИК",
                "Режим",
                "ΔARI",
                "Нижняя",
                "Верхняя",
                "Средняя максимальная потеря полного TV",
            ],
        ),
        "Механическое сохранение двух самых крупных долей в этих двух генераторах также выбирает {1,2}: их большие базовые уровни заложены в генерацию. Это ограничивает интерпретацию такого успеха. На перекрёстном сигнале та же эвристика может потерять целую ось. Для прямого сравнения 12.0-D (штатный Б), TD1 и геометрическое A повторены на общих первых четырёх файлах каждого базового условия. Далее средние ARI автоматических основных меток по этим четырём файлам, без заявлений о превосходстве по столь малой подсерии.",
        md(
            pastsum.pivot(index="sc", columns="method", values="ARI").reset_index(),
            ["sc", "full", "12D_B", "TD1", "A", "mean_pair", "MV1", "OL1_locked"],
            [
                "OL1",
                "Полный",
                "12.0-D",
                "TD1",
                "Геометрический A",
                "Две крупнейшие",
                "MV1",
                "Заданный состав OL1",
            ],
        ),
        "## Отрицательные контроли и обоснованная альтернатива",
        md(
            s.query(
                "method in ('MV1','Rotated','Single') and sc in (0,10,11,13,14) and mode=='auto'"
            ),
            [
                "method",
                "sc",
                "support",
                "reduced",
                "delta",
                "delta_J",
                "mixture_J",
                "repeat_mask",
                "repeat_model",
            ],
            [
                "Метод",
                "OL1",
                "Смесь принята",
                "Сокращений",
                "ΔARI",
                "Δ худшего Жаккара",
                "Худший Жаккар смеси",
                "Повтор состава",
                "Повтор свидетельства, осей и k",
            ],
        ),
        "Жаккар определяется как минимум по истинным типам от лучшего совпадения с полученной группой. Нулевое изменение при отказе показывает сохранение качества полной базы. Уровни C5/C10/C15/C20, Q95, гипергеометрическая повторяемость, максимальная потеря полного TV и данные каждого файла приведены в книге. Высокая устойчивость полного состава совместима со сменой модельных осей и числа компонент.",
        md(
            g.query("criterion=='Ложное разделение градиента'"),
            ["method", "estimate", "bound", "passed"],
            [
                "Метод",
                "Частота ложного разделения",
                "Точная верхняя 95%",
                "Порог ≤0,10",
            ],
        ),
        "На градиенте два линейных контраста могут образовать узкую наклонную полосу. Независимый непрерывный фон плохо описывает её, а смесь малых эллипсов аппроксимирует её вполне успешно. В таблице корреляция рассчитана только для двумерных номинаций. Отдельный контроль подставляет в плотностную проверку истинную пару и k=2. Даже у информативной пары выигрыш смеси против гладкого фона часто близок к нулю.",
        md(
            mm,
            ["method", "sc", "n", "both", "corr", "score", "pair_score"],
            [
                "Метод",
                "OL1",
                "УИК",
                "Номинаций двух осей",
                "Средний модуль r",
                "Выигрыш номинанта, нат/УИК",
                "Выигрыш заданной пары",
            ],
        ),
        md(
            mm.query("method=='MV1' and sc==14"),
            ["sc", "n", "fixed_original", "fixed_rotated"],
            [
                "Парное вмешательство",
                "УИК",
                "Исходных допусков из 32",
                "Допусков после одного поворота фона",
            ],
        ),
        "В парном вмешательстве те же исходные оси, k, смесь, строки обучения и проверки. Менялся только класс непрерывного конкурента.",
        "Поворот непрерывного фона обучен только по тренировочным строкам. После протоколирования альтернативы она проверена на новых генерациях. Вариант Single дополнительно ограничивает поиск одним контрастом. Вариант GaussianNull в основной серии убирает непрерывный равномерный фактор. Сравнивать MV1 и Rotated по отдельным файлам нельзя из-за разных семян; внутри каждой серии сравнения парные.",
        md(
            s.query("method in ('Rotated','Single') and sc in (3,5) and mode=='auto'"),
            [
                "method",
                "sc",
                "n",
                "support",
                "reduced",
                "exact",
                "delta",
                "repeat_useful",
            ],
            [
                "Метод",
                "OL1",
                "УИК",
                "Смесь принята",
                "Сокращений",
                "Точно {1,2}",
                "ΔARI",
                "Повтор полезного состава",
            ],
        ),
        "## Решение",
        "Многомерная смесь способна дать воспроизводимый выигрыш предсказательной плотности при отсутствии дискретных типов. Допуск коррелированного непрерывного конкурента устранил ложные подтверждения на проверенном градиенте, но не обеспечил требуемого обнаружения полезных сокращений в двух сценариях. Ограничение одной осью также резко ухудшает результат при перекрёстных различиях. Оснований для переноса на реальные УИК нет.",
        "Для дальнейшей работы обоснован узкий диагностический вопрос: можно ли отличить два перекрывающихся типа от одного непрерывного закона, если отдельно идентифицирована внутритиповая вариативность по повторным сопоставимым измерениям. Прежде чем расширять банк направлений, нужны такие измерения либо защищаемые ограничения на форму непрерывного фона. Вывод относится к проверенным моделям и генераторам. Сохранение полного профиля не устанавливает необходимость каждой доли. [Модель и сложность](METHOD.md) · [Исходный протокол](DESIGN.md) · [Протокол альтернативы](ALTERNATIVE.md)",
    ]
    (R / "REPORT.md").write_text("\n\n".join(sections) + "\n")
    with ZipFile(R / "MV1.xlsx") as z:
        assert z.testzip() is None
    print(
        len(files),
        "rows;",
        len(g),
        "gates;",
        len(label_tables[0]) + len(label_tables[1]),
        "synthetic precinct rows",
    )


if __name__ == "__main__":
    publish()
