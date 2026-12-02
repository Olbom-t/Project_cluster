"""One three-way decision for each nomination rule, with an independent absolute flag."""

from outcomes import HERE, AREA, OUT, IDS, CONTROL, METHODS, read, old, pd, np, ext, cm
from scipy.stats import t
from zipfile import ZipFile

LOWER_FIELDS = [
    "delta_ARI",
    "delta_J",
    "gain_Q",
    "gain_C",
    "slack_q",
    "slack_c10",
    "slack_sil",
    "slack_bigq",
    "slack_worst",
]


def lower(v):
    assert len(v) > 1 and v.notna().all()
    return v.mean() - t.ppf(1 - 0.05 / 48, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def external_verdict(candidate, external):
    if not candidate.reduced:
        return "полный профиль"
    passes = True
    q_pass = bool(candidate.qpath)
    c_pass = bool(candidate.cpath)
    for model in ("hyper", "multi"):
        z = external[external.model == model]
        if len(z) != 16:
            raise ValueError(
                "A positive decision needs 16 complete selections per model"
            )
        passes &= (
            z.reduced.mean() >= 0.9
            and lower(z.delta_ARI) > -0.02
            and lower(z.delta_J) > -0.02
        )
        passes &= all(
            lower(z[k]) >= -1e-12 for k in LOWER_FIELDS if k.startswith("slack_")
        )
        q_pass &= (
            z.ARI.mean() >= 0.5
            and z.gain_Q.mean() >= 0.01
            and lower(z.gain_Q) > 0
            and z.gain_C.mean() >= -0.02
        )
        c_pass &= (
            z.ARI.mean() >= 0.5
            and z.gain_C.mean() >= 0.05
            and lower(z.gain_C) > 0
            and z.gain_Q.mean() >= -0.01
        )
    if not passes:
        return "полный профиль"
    return "улучшающее сокращение" if q_pass or c_pass else "достаточное сокращение"


def parts(mask, names):
    blocks = old.spec(mask)

    def title(b):
        return " + ".join(n for j, n in enumerate(names) if b >> j & 1)

    return " | ".join(title(b) for b in blocks), title(
        ((1 << len(names)) - 1) ^ sum(blocks)
    )


def main():
    summaries = []
    decisions = []
    models = []
    replays = []
    assessments = []
    winners = []
    alternatives = []
    labels = []
    legacy = read(ext.HERE / "tables/Сводка.csv").set_index("id")
    orig = read(ext.HERE / "tables/Сравнение.csv")
    for i in (*IDS, CONTROL):
        folder = OUT / str(i)
        n = read(folder / "native.csv")
        facts = read(folder / "native_masks.csv")
        f, c, names, truth = ext.data(i)
        d = len(names)
        h = legacy.loc[i]
        base = read(ext.OUT / str(i) / "native.csv").query("test=='baseline'").iloc[0]
        all_labels = read(folder / "labels.csv")
        main = all_labels[["source_line", "uik"]].copy().assign(file=i)
        raw_base = read(ext.OUT / str(i) / "labels.csv").full.to_numpy()
        if "mask" in facts:
            for _, r in facts.iterrows():
                blocks, missing = parts(r["mask"], names)
                assessments.append(
                    dict(r.to_dict(), file=i, blocks=blocks, omitted=missing)
                )
        for _, w in n.iterrows():
            method = w.method
            R = 16 if w.reduced else 2
            draws = []
            counts = {}
            for m in ["hyper", "multi"]:
                for j in range(R):
                    tag = f"{m}_{j:02}"
                    a = read(folder / (tag + ".csv")).set_index("method").loc[method]
                    draws.append(dict(a.to_dict(), model=m, rep=j, method=method))
                    for s in str(a.alternatives).split("|"):
                        if s != "nan":
                            counts[s, m] = counts.get((s, m), 0) + 1
            z = pd.DataFrame(draws)
            for m, g in z.groupby("model"):
                record = dict(
                    file=i,
                    method=method,
                    model=m,
                    R=len(g),
                    reduced=int(g.reduced.sum()),
                    same_dim=int((g.dim == w["dim"]).sum()),
                    same_mask=int((g["mask"] == w["mask"]).sum()),
                    different_masks=g["mask"].nunique(),
                    mean_ARI=g.ARI.mean(),
                    mean_J=g.J.mean(),
                )
                for k in LOWER_FIELDS:
                    record[k + "_mean"] = g[k].mean()
                    record[k + "_lower"] = lower(g[k])
                models.append(record)
            replays.extend(draws)
            outcome = external_verdict(w, z)
            adopt = outcome != "полный профиль"
            primary = w if adopt else base
            main[method] = all_labels[method] if adopt else raw_base
            alt_native = set(str(w.alternatives).split("|")) - {"nan"}
            min_alts = sorted(
                s
                for s in alt_native
                if int(facts.loc[facts["mask"] == s, "dim"].iloc[0]) == w["dim"]
            )
            for s in min_alts:
                blocks, missing = parts(s, names)
                af = facts[facts["mask"] == s].iloc[0]
                rec = dict(
                    file=i,
                    method=method,
                    mask=s,
                    dim=w["dim"],
                    blocks=blocks,
                    omitted=missing,
                    chosen=s == w["mask"],
                    internally_H=counts.get((s, "hyper"), 0),
                    internally_M=counts.get((s, "multi"), 0),
                )
                # Equality of partitions is transitive, including up to relabelling. On the reused
                # positive control this gives fixed-alternative scores from existing selected fits.
                evidence = []
                for rr in draws:
                    tab = read(folder / (rr["tag"] + "_masks.csv"))
                    hit = tab[tab["mask"] == s]
                    if len(hit) != 1 or not bool(hit.iloc[0].accepted):
                        continue
                    r = hit.iloc[0]
                    b = read(
                        (ext.OUT / str(i) / (rr["tag"] + ".csv"))
                        if (ext.OUT / str(i) / (rr["tag"] + ".csv")).exists()
                        else OUT / "stage" / str(i) / (rr["tag"] + ".csv")
                    )
                    b = b[b.test == "baseline"].iloc[0]
                    if (
                        af.get("ARI_base") != 1.0
                        or r.get("ARI_base") != 1.0
                        or rr["delta_ARI"] != 0
                        or rr["delta_J"] != 0
                    ):
                        continue
                    evidence.append((rr["model"], r.q - b.q, r.c10 - b.c10))
                rec["identical_native_and_draw_H"] = sum(
                    k == "hyper" for k, q, cov in evidence
                )
                rec["identical_native_and_draw_M"] = sum(
                    k == "multi" for k, q, cov in evidence
                )
                alternatives.append(rec)
            decisions.append(
                dict(
                    file=i,
                    method=method,
                    outcome=outcome,
                    mask=primary["mask"],
                    dim=primary["dim"],
                    independent_full=d - 1,
                    n=len(f),
                    k=primary.k,
                    alg=primary.alg,
                    q=primary.q,
                    c10=primary.c10,
                    sil=primary.sil,
                    absolute=primary.c10 >= 0.9 - 1e-12,
                    native_proposals=w.proposed,
                    native_NI=len(alt_native),
                    minimal_native_options=len(min_alts),
                    complete=bool(h.complete) if method == "CM1.2-D" else None,
                )
            )
            if method == "CM1.2-D":
                historical = orig[(orig.id == i) & (orig.method == "CM1.1-D")].iloc[0]
                summaries.append(
                    dict(
                        file=i,
                        n=len(f),
                        mask=primary["mask"],
                        dim_source=d - 1,
                        dim_final=primary["dim"],
                        outcome=outcome,
                        q=primary.q,
                        c10=primary.c10,
                        absolute=primary.c10 >= 0.90 - 1e-12,
                        original_CM11_dim=historical["dim"],
                        bank=h.bank,
                        fitted=h.fitted,
                        certificates=h.witness + h.descendant,
                        not_fitted_in_bank=h.budget,
                        outside=h.outside_bank,
                        complete=h.complete,
                        unresolved_NI=h.indeterminate if i in IDS else 0,
                    )
                )
        labels.append(main)
    result = pd.DataFrame(decisions)
    legacy_results = orig[
        orig.id.isin(IDS)
        & orig.method.isin(["CM1.1-D", "12.0-D", "GA1", "mass", "variance"])
    ].copy()
    desc = pd.DataFrame(
        [
            (
                "Сводка",
                "Полный профиль, достаточное или улучшающее сокращение. Абсолютный C10≥0,90 — независимый столбец. Все TV и доли на шкале 0–1. Файл 201 — повтор прежнего контроля, отдельно от десяти кампаний.",
            ),
            (
                "Сравнение",
                "Источники составов проходят одно новое правило. CM1.2-D и CM1.1-D с общим допуском используют один и тот же поиск. У 12.0-D B взяты все адаптивные номинанты. Для GA1 сохраняется геометрический фильтр.",
            ),
            (
                "Исторические решения",
                "Опубликованные решения при собственных старых правилах. Лист «Общий допуск» показывает эффект стандартизации отдельно.",
            ),
            (
                "Альтернативы",
                "internally_H/M — в скольких полных перевыборах конкретный состав прошёл внутренний NI. identical_native_and_draw — подтверждённое тождество с базовой разметкой исходно и на повторе. Разные маски могут задавать совпадающую геометрию или одно и то же разбиение.",
            ),
            (
                "Допуск составов",
                "failures — конкретные причины отказа. protected_pair — сжатие защищённой пары. uncertain — неопределённость модельной проверки. Маски блоков даны в исходном порядке, пропущенные доли сохраняют исходный знаменатель.",
            ),
            (
                "Внешние проверки",
                "slack — подписанный запас до прежней границы неухудшения. Для NI нужны неотрицательные нижние границы по форме и строго >−0,02 для изменений ARI и J*. При двух повторах интервалы диагностические.",
            ),
            (
                "Метки",
                "Для каждой УИК и каждого общего способа отбора сохранена одна основная метка. Ключ — file и source_line.",
            ),
        ],
        columns=["Поле", "Смысл"],
    )
    for row in decisions:
        if row["method"] == "CM1.2-D":
            winners.append(dict(row, method="CM1.1-D с общим допуском"))
    tabs = {
        "Пояснения": desc,
        "Сводка": pd.DataFrame(summaries),
        "Общий допуск": pd.concat([result, pd.DataFrame(winners)], ignore_index=True),
        "Исторические решения": legacy_results,
        "Допуск составов": pd.DataFrame(assessments),
        "Минимальные альтернативы": pd.DataFrame(alternatives),
        "Внешние проверки": pd.DataFrame(models),
        "Полные повторы": pd.DataFrame(replays),
        "Метки": pd.concat(labels, ignore_index=True),
    }
    folder = HERE / "tables"
    folder.mkdir(exist_ok=True)
    with pd.ExcelWriter(HERE / "CM1_2.xlsx", engine="xlsxwriter") as w:
        for name, tab in tabs.items():
            tab.to_csv(folder / (name + ".csv"), index=False)
            tab.to_excel(w, sheet_name=name, index=False)
            sh = w.sheets[name]
            sh.freeze_panes(1, 2)
            sh.autofilter(0, 0, len(tab), len(tab.columns) - 1)
            sh.set_column(0, len(tab.columns) - 1, 16)
    with ZipFile(HERE / "CM1_2.xlsx") as z:
        assert z.testzip() is None


if __name__ == "__main__":
    main()
