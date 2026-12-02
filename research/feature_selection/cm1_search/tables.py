"""Audit disjoint counts, necessary feature distinctions and exact high-dimensional slice."""

from itertools import combinations
from functools import lru_cache
from screening import ALL, D, IDS, HERE, OUT, read, groups, name, np, pd, json

REGIONS = dict(
    zip(
        IDS,
        [
            "Краснодарский край",
            "Москва",
            "Московская область",
            "Иркутская область",
            "Волгоградская область",
        ],
    )
)


EXCEL_NAMES = {
    "id": "ID",
    "region": "Регион",
    "n": "УИК",
    "B": "Размер семьи",
    "total": "Размер слоя",
    "inherited": "Отказ по архивным парам",
    "hist_ruled": "Отказ по архивным парам",
    "bank": "Отказ по парам после старого банка",
    "bank_ruled": "Отказ по парам после старого банка",
    "pairs": "Пар-свидетелей",
    "pair_ruled": "Отказ по всем парам",
    "point_ruled": "Дополнительный единичный отказ",
    "covered": "Всего исключено",
    "open": "Без итогового вердикта",
    "panel_open": "Без сертификата пары",
    "fraction": "Охват",
    "lower": "Нижняя граница",
    "upper": "Верхняя граница",
    "best": "Принятая размерность",
    "nominees": "Нативных номинаций",
    "new_fits": "Новых кластерных оценок",
    "budget": "Отложено ранее",
    "remaining_bank": "Остаток прежнего банка",
    "joint": "Совместных запретов",
    "alg": "Алгоритм",
    "k": "Групп",
    "dim": "Размерность",
    "mask": "Маска",
    "blocks": "Состав по позициям бюллетеня",
    "search": "Этап поиска",
    "failures": "Нарушенные условия",
    "old_bad": "Нарушений назначений",
    "rescued": "Восстановлено назначений",
    "op": "Операция",
    "a": "Позиция A",
    "b": "Позиция B",
    "forbidden": "Парный запрет",
    "line_i": "Исходная строка i",
    "line_j": "Исходная строка j",
    "merge1": "Первое слияние",
    "merge2": "Второе слияние",
    "position": "Позиция в бюллетене",
    "feature": "Партия",
    "forbidden_merges": "Запрещённых слияний",
    "forbidden_double_omit": "Запрещённых парных исключений",
    "status": "Итог",
    "q": "Q95",
    "c10": "C10",
    "sil": "Силуэт",
}


@lru_cache(None)
def stirling(n, k):
    if n == 0 or k == 0 or k > n:
        return int(n == k == 0)
    return stirling(n - 1, k - 1) + k * stirling(n - 1, k)


def term(a):
    return [j + 1 for j in range(D) if a >> j & 1]


def describe(mask):
    s = groups(mask)
    return " | ".join("+".join(map(str, term(b))) for b in s) + (
        "; исключены " + ",".join(map(str, term(ALL ^ sum(s)))) if sum(s) != ALL else ""
    )


def report():
    summaries = []
    layers = []
    fits = []
    relations = []
    interactions = []
    features = []
    shortlist = []
    atoms = [1 << j for j in range(D)]
    for i in IDS:
        path = OUT / str(i)
        meta = json.loads((path / "input.json").read_text())
        panel = np.loadtxt(path / "final_pairs.txt", dtype=np.int64)
        Z = panel[:, 3:].T
        partial = np.zeros((1 << D, len(panel)), dtype=np.int64)
        for t in range(1, 1 << D):
            b = t & -t
            partial[t] = partial[t ^ b] + Z[b.bit_length() - 1]
        cost = np.abs(partial)

        def witness(s):
            hits = np.flatnonzero(25 * cost[list(s)].sum(0) <= panel[:, 2])
            return int(hits[0]) if len(hits) else -1

        hist = read(
            HERE.parent / "cm1_sufficient/results" / str(i) / "native_masks.csv"
        )
        before = read(HERE.parent / "cm1_expanded/results" / str(i) / "coverage.csv")
        f = [
            hist.assign(search="архив CM1.2-D"),
            read(path / "new_fits.csv").assign(search="отложенный банк"),
        ]
        if (path / "global_fits.csv").exists():
            f.append(read(path / "global_fits.csv").assign(search="глобальный поиск"))
        df = pd.concat(f, ignore_index=True).drop_duplicates("mask")
        assert not df.accepted.fillna(False).any(), (
            "Native nominee requires a full CM1.2-D replay"
        )
        extra = df[df["failures"] != "protected_pair"].copy()
        assert all(witness(groups(s)) == -1 for s in extra["mask"])
        assert extra.failures.str.contains("individual").all()
        extra["id"] = i
        extra["blocks"] = extra["mask"].map(describe)
        fits.extend(extra.to_dict("records"))
        levels = read(path / "final_census.csv")
        old = read(path / "historic_census.csv")
        initial = read(path / "census.csv")
        levels["hist_ruled"] = levels.total - old.panel_open
        levels["bank_ruled"] = levels.total - initial.panel_open
        levels["pair_ruled"] = levels.total - levels.panel_open
        levels["point_ruled"] = (
            levels.dim.map(extra.dim.value_counts()).fillna(0).astype(int)
        )
        levels["open"] = levels.panel_open - levels.point_ruled
        levels["id"] = i
        for r in levels.itertuples():
            d = r.dim
            assert r.total == stirling(D, d + 1) + stirling(D + 1, d + 1) - stirling(
                D, d
            )
            assert 0 <= r.hist_ruled <= r.bank_ruled <= r.pair_ruled <= r.total
        assert levels.total.sum() == 1382958528 and (levels.open >= 0).all()
        layers.extend(levels.to_dict("records"))
        surviving = read(path / "bank_survivors.csv")
        surviving["status"] = np.where(
            surviving["mask"].isin(extra["mask"]),
            "индивидуальный отказ",
            "парная защита пройдена, итог открыт",
        )
        surviving["id"] = i
        shortlist.extend(surviving.to_dict("records"))
        certified = set(read(path / "cones.csv")["mask"])
        assert all(witness(groups(s)) >= 0 for s in certified)
        alone = {}
        for a, b in combinations(atoms, 2):
            others = set(atoms) - {a, b}
            for cat, s in [
                ("слияние", (*others, a | b)),
                ("исключение двух", tuple(others)),
            ]:
                # Every elementary pair is present in the original bank and went through the full guard.
                m = name(s)
                assert m in set(before["mask"])
                w = witness(s)
                assert (w >= 0) == (m in certified)
                relations.append(
                    dict(
                        id=i,
                        op=cat,
                        a=term(a)[0],
                        b=term(b)[0],
                        forbidden=w >= 0,
                        line_i=panel[w, 0] if w >= 0 else None,
                        line_j=panel[w, 1] if w >= 0 else None,
                    )
                )
                if cat == "слияние":
                    alone[a | b] = w >= 0
        # Exact cross-check: all 1,274 states of dimension 12 by independent construction.
        top = []
        for a, b in combinations(atoms, 2):
            rest = set(atoms) - {a, b}
            top.extend([(*rest, a | b), tuple(rest)])
            top.extend([(*(rest - {v}), a | b) for v in rest])
        assert len(set(map(name, top))) == len(top) == 1274
        assert sum(witness(s) < 0 for s in top) == int(levels.iloc[-1].panel_open)
        for e, h in combinations(alone, 2):
            if e & h or alone[e] or alone[h]:
                continue
            s = tuple(b for b in atoms if not b & (e | h)) + (e, h)
            w = witness(s)
            if w >= 0:
                interactions.append(
                    dict(
                        id=i,
                        merge1="+".join(map(str, term(e))),
                        merge2="+".join(map(str, term(h))),
                        line_i=panel[w, 0],
                        line_j=panel[w, 1],
                    )
                )
        local_rel = pd.DataFrame([r for r in relations if r["id"] == i])
        for j in range(1, D + 1):
            t = local_rel[local_rel.a.eq(j) | local_rel.b.eq(j)]
            features.append(
                dict(
                    id=i,
                    position=j,
                    feature=meta["names"][j - 1],
                    forbidden_merges=int(t[t.op == "слияние"].forbidden.sum()),
                    forbidden_double_omit=int(
                        t[t.op == "исключение двух"].forbidden.sum()
                    ),
                )
            )
        baseline = read(
            HERE.parent / "cm1_sufficient/results" / str(i) / "native.csv"
        ).iloc[0]
        summaries.append(
            dict(
                id=i,
                region=REGIONS[i],
                n=meta["n"],
                B=1382958528,
                inherited=int(levels.hist_ruled.sum()),
                bank=int(levels.bank_ruled.sum()),
                pairs=len(panel),
                pair_ruled=int(levels.pair_ruled.sum()),
                point_ruled=len(extra),
                covered=int((levels.total - levels.open).sum()),
                open=int(levels.open.sum()),
                fraction=1 - levels.open.sum() / levels.total.sum(),
                lower=int(levels[levels.open > 0].dim.min()),
                upper=13,
                best=13,
                nominees=0,
                new_fits=sum(extra.search != "архив CM1.2-D"),
                budget=meta["hist_budget"],
                remaining_bank=int(sum(~surviving["mask"].isin(extra["mask"]))),
                joint=sum(r["id"] == i for r in interactions),
                alg=baseline.alg,
                k=int(baseline.k),
                Q95=baseline.q,
                C10=baseline.c10,
            )
        )
    tables = {
        "summary": summaries,
        "dimensions": layers,
        "native_fits": fits,
        "elementary": relations,
        "joint": interactions,
        "features": features,
        "remaining_bank": shortlist,
    }
    for tab, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / (tab + ".csv"), index=False)
    with pd.ExcelWriter(HERE / "CM1_search.xlsx", engine="openpyxl") as writer:
        for (tab, rows), sheet in zip(
            tables.items(),
            [
                "Сводка",
                "Размерности",
                "Кластерные проверки",
                "Пары признаков",
                "Совместные запреты",
                "Признаки",
                "Отложенный банк",
            ],
        ):
            table = pd.DataFrame(rows)
            names = EXCEL_NAMES.copy()
            if tab == "native_fits":
                names["upper"] = "Верхняя граница ΔQ95"
            table.rename(columns=names).to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            ws.freeze_panes = "C2"
            ws.auto_filter.ref = ws.dimensions
            for key, col in zip(table.columns, ws.columns):
                if key in {"fraction", "Q95", "C10", "q", "c10"}:
                    for cell in col[1:]:
                        cell.number_format = "0.00%"
                elif key in {
                    "total",
                    "B",
                    "inherited",
                    "hist_ruled",
                    "bank",
                    "bank_ruled",
                    "open",
                    "covered",
                    "point_ruled",
                    "panel_open",
                    "pair_ruled",
                    "n",
                }:
                    for cell in col[1:]:
                        cell.number_format = "#,##0"
                ws.column_dimensions[col[0].column_letter].width = min(
                    65, max(9, max(len(str(c.value or "")) for c in col) + 1)
                )
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    report()
