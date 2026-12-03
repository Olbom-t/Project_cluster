"""Publish near-full native evidence and the shared-gate baselines."""

from near_search import HERE, AREA, IDS, read, pd
from screening import OUT as PREVIOUS
from publish_decisions import parts


def describe(mask):
    retained, omitted = parts(mask, [str(j) for j in range(1, 15)])
    return retained + (" / исключены " + omitted if omitted else "")


FAMILY = {
    "merge": "Слияние",
    "omit2": "Двойное исключение",
    "mixed": "Слияние и исключение",
    "joint11": "Композиция размерности 11",
}
LABELS = {"medoids": "медоиды", "hierarchy": "иерархия"}
FIELDS = {
    "id": "ID",
    "region": "Регион",
    "n": "УИК",
    "baseline": "Базовый алгоритм",
    "k": "Групп",
    "baseq": "Q95 базы",
    "basec": "C10 базы",
    "elem": "Элементарных проверено",
    "epair": "Элементарных парных отказов",
    "mixed_pair": "Парных отказов смешанных",
    "closed12": "Всего закрыто при d=12",
    "open12": "Без вердикта при d=12",
    "joint11": "Предложено при d=11",
    "closed11": "Закрыто при d=11",
    "universal": "Составов с отказом при всех 22 настройках",
    "fits": "Новых адаптивных оценок",
    "outcome": "Решение",
    "mask": "Маска",
    "blocks": "Позиции бюллетеня",
    "dim": "Размерность",
    "family": "Операция",
    "status": "Результат проверки",
    "failures": "Нарушения",
    "alg": "Алгоритм",
    "q": "Q95",
    "c10": "C10",
    "sil": "Силуэт",
    "old_bad": "Проблемных назначений",
    "rescued": "Восстановлено",
    "pilot_ARI": "ARI пилота",
    "wrong": "Проблемных на пилоте",
    "irreparable": "Невосстановимых по знаку на пилоте",
    "loss95": "Q95 потерь TV на пилоте",
    "method": "Метод",
    "count": "Составов",
    "line_i": "Строка i",
    "line_j": "Строка j",
    "pair_gate": "Парная защита",
}


def publish():
    pri = read(PREVIOUS / "summary.csv").set_index("id")
    totals = []
    ledger = []
    comparisons = []
    counts = []
    fit_records = []
    for i in IDS:
        directory = HERE / "results" / str(i)
        p = directory / "native"
        t = read(p / "final.csv")
        choice = read(p / "verdict.csv").iloc[0]
        if choice.reduced:
            outcome = (directory / "external.txt").read_text().strip()
        else:
            outcome = "полный профиль"
        t["id"] = i
        t["blocks"] = t["mask"].map(describe)
        native = read(AREA / "cm1_sufficient/results" / str(i) / "native.csv")
        arch = read(AREA / "cm1_sufficient/results" / str(i) / "native_masks.csv")
        h = pri.loc[i]
        e = t[t.family.isin(["merge", "omit2"])]
        m = t[t.family == "mixed"]
        l = t[t.family == "joint11"]
        new = t[t.status == "adaptive"]
        row = dict(
            id=i,
            region=h.region,
            n=h.n,
            baseline=LABELS[h.alg],
            k=h.k,
            baseq=h.Q95,
            basec=h.C10,
            elem=len(e),
            epair=sum(e.pair_gate == "fail"),
            mixed_pair=sum(m.pair_gate == "fail"),
            closed12=sum((t.dim == 12) & (t.status != "open")),
            open12=sum((t.dim == 12) & (t.status == "open")),
            joint11=len(l),
            closed11=sum(l.status != "open"),
            universal=sum(t.status == "all_settings"),
            fits=len(new),
            outcome=outcome,
        )
        totals.append(row)
        counts.extend(
            t.groupby(["family", "status"])
            .size()
            .rename("count")
            .reset_index()
            .assign(id=i)
            .to_dict("records")
        )
        ledger.extend(t.to_dict("records"))
        fit_records.extend(new.to_dict("records"))
        comparisons.append(
            dict(
                id=i,
                method="12.0-D",
                dim=13,
                alg=h.alg,
                k=h.k,
                q=h.Q95,
                c10=h.C10,
                outcome="полный профиль",
            )
        )
        for method in ["mass", "variance"]:
            facts = arch[
                arch.methods.fillna("")
                .str.split("|", regex=False)
                .map(lambda items: method in items)
            ]
            assert len(facts) == 1
            r = facts.iloc[0]
            v = native[native.method == method].iloc[0]
            assert not v.reduced
            comparisons.append(
                dict(
                    id=i,
                    method=method,
                    mask=r["mask"],
                    blocks=describe(r["mask"]),
                    dim=r.dim,
                    alg=r.alg,
                    k=r.k,
                    q=r.q,
                    c10=r.c10,
                    old_bad=r.old_bad,
                    rescued=r.rescued,
                    failures=r.failures,
                    outcome="полный профиль",
                )
            )
        comps = t[t["mask"] == choice.selected]
        rr = comps.iloc[0] if choice.reduced and outcome != "полный профиль" else None
        comparisons.append(
            dict(
                id=i,
                method="CM1.2-D, поиск около полного",
                dim=rr.dim if rr is not None else 13,
                mask=choice.selected if rr is not None else ".".join(str(1<<j) for j in range(14)),
                alg=rr.alg if rr is not None else h.alg,
                k=rr.k if rr is not None else h.k,
                q=rr.q if rr is not None else h.Q95,
                c10=rr.c10 if rr is not None else h.C10,
                outcome=outcome,
            )
        )
    frames = {
        "summary": pd.DataFrame(totals),
        "counts": pd.DataFrame(counts),
        "compare": pd.DataFrame(comparisons),
        "fits": pd.DataFrame(fit_records),
        "ledger": pd.DataFrame(ledger),
    }
    sheets = ["Итог", "Охват", "Сравнение", "Адаптивные проверки", "Все составы"]
    for key, df in frames.items():
        df.to_csv(HERE / "results" / (key + ".csv"), index=False)
    with pd.ExcelWriter(HERE / "CM1_near.xlsx", engine="openpyxl") as writer:
        for (key, df), sheet in zip(frames.items(), sheets):
            df = df.copy()
            if "family" in df:
                df["family"] = df.family.map(FAMILY)
            if "status" in df:
                df["status"] = df.status.replace(
                    {
                        "pair": "Архивная пара",
                        "pair_full": "Защищённая пара",
                        "open": "Открыт",
                        "adaptive": "Штатная адаптивная проверка",
                        "all_settings": "Отказ при всех настройках",
                        "historical": "Архивный индивидуальный отказ",
                    }
                )
            df.rename(columns=FIELDS).to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            ws.freeze_panes = "C2"
            ws.auto_filter.ref = ws.dimensions
            for key, col in zip(df.columns, ws.columns):
                ws.column_dimensions[col[0].column_letter].width = min(
                    65, max(9, max(len(str(c.value or "")) for c in col) + 1)
                )
                if key in ("q", "baseq", "c10", "basec", "loss95"):
                    for c in col[1:]:
                        c.number_format = "0.00%"
    print(frames["summary"].to_string(index=False), flush=True)


if __name__ == "__main__":
    publish()
