"""Publish tables with disjoint layer counts. All arrays are limited to the five files."""

import sqlite3, json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
IDS = (3, 5, 7, 14, 17)


def publish():
    dataset = []
    ledger = []
    certs = []
    audits = []
    compar = pd.read_csv(AREA / "cm1_near/results/compare.csv")
    compar = compar[compar.method.isin(["12.0-D", "mass", "variance"])]
    old = pd.read_csv(AREA / "cm1_near/results/summary.csv").set_index("id")
    for i in IDS:
        directory = HERE / "results" / str(i)
        orig = pd.read_csv(AREA / "cm1_near/results" / str(i) / "native/final.csv")
        orig = orig[orig.dim == 12]
        pending = set(orig.loc[orig.status == "open", "mask"])
        with sqlite3.connect(directory / "native.sqlite") as db:
            rows = db.execute(
                "select mask,mode,evidence,seconds from verdict order by mask"
            ).fetchall()
        assert {r[0] for r in rows} == pending
        selected = []
        direct = uncertain = 0
        duration = 0
        for mask, mode, ev, secs in rows:
            duration += secs
            e = json.loads(ev)
            if mode == "all_settings":
                codes = [r["reason"] for r in e]
                for r in e:
                    certs.append(dict(id=i, mask=mask, **r))
                row = dict(
                    id=i,
                    mask=mask,
                    mode=mode,
                    settings=len(codes),
                    individual=sum(r in (0, 1, 2, 5) for r in codes),
                    quality=sum(r in (3, 4) for r in codes),
                )
            else:
                direct += 1
                if e["accepted"]:
                    selected.append(mask)
                if e.get("test") == "uncertain":
                    uncertain += 1
                row = dict(id=i, mask=mask, mode=mode, **e)
            ledger.append(row)
        nomination = len(selected)
        if nomination:
            result = pd.read_csv(directory / "external.csv")
            assert set(result["mask"]) == set(selected)
            passed = int(result["confirmed"].sum())
        else:
            passed = 0
        dataset.append(
            dict(
                id=i,
                region=old.loc[i, "region"],
                n=int(old.loc[i, "n"]),
                previous=1274 - len(rows),
                new=len(rows),
                all_settings=len(rows) - direct,
                adaptive=direct,
                nominees=nomination,
                uncertain=uncertain,
                confirmed=passed,
                total=1274,
                open=0,
                base_q=old.loc[i, "baseq"],
                base_k=int(old.loc[i, "k"]),
                seconds=duration,
            )
        )
        ad = pd.read_csv(directory / "audit.csv")
        co = pd.read_csv(directory / "full_only.csv")
        assert set(ad["mask"]) == set(co["mask"])
        audits.append(ad.merge(co, on=["id", "source", "mask"], validate="one_to_one"))
    a = pd.concat(audits, ignore_index=True)
    sm = pd.DataFrame(dataset)
    l = pd.DataFrame(ledger)
    certificates = pd.DataFrame(certs)
    root = HERE / "results"
    certificates.to_csv(root / "witnesses.csv.gz", index=False)
    detail = pd.read_csv(root / "examples.csv")
    direction = pd.read_csv(root / "direction.csv")
    noise = pd.read_csv(root / "noise.csv")
    methods = compar.copy()
    methods["profile_q_reported"] = np.where(
        methods.method == "12.0-D", "полный", "кандидат до отказа"
    )
    from sample_estimate import estimate

    frames = [
        ("Потери защищённых пар", "pair_losses", pd.read_csv(root / "pair_losses.csv")),
        ("Оценка по выборке", "sample_estimate", estimate(a, sm)),
        ("Слой 12", "summary", sm),
        ("Новые составы", "decisions", l),
        ("Аудит назначений", "guard", a),
        ("Сравнение", "baselines", methods),
        ("Два направления", "direction", direction),
        ("Полный профиль H и M", "noise", noise),
        ("Примеры УИК", "examples", detail),
    ]
    headers = {
        "persist_without_compression": "Отказ сохраняется на исходном TV",
        "arise_with_compression": "Отказ возникает при смене метрики",
        "full_only_rejected": "Те же группы, оба расстояния полные",
        "id": "ID",
        "region": "Регион",
        "n": "Число УИК",
        "previous": "Закрыто ранее",
        "new": "Новых вердиктов",
        "all_settings": "Отказ при всех настройках",
        "adaptive": "Штатных оценок",
        "nominees": "Нативных номинаций",
        "uncertain": "Неопределённо",
        "confirmed": "Подтверждено",
        "total": "Составов в слое",
        "open": "Открыто",
        "base_q": "Q95 базы",
        "base_k": "Групп в базе",
        "seconds": "Секунд на новые вердикты",
        "mask": "Маска",
        "mode": "Способ проверки",
        "settings": "Настроек",
        "individual": "Индивидуальных свидетельств",
        "quality": "Групповых свидетельств",
        "rejected": "Назначений отклонено",
        "same_config_full_bad": "Отказы при тех же настройках на полном профиле",
        "same_labels_wrong": "Нарушения при фиксированных исходных метках",
        "extra": "Дополнительно объяснено медоидами",
        "remaining": "Осталось нарушений",
        "changed": "Изменилось окружение",
        "admissible_changes": "Поддержанные изменения с улучшением Q90",
        "q90_worse": "Локальный Q90 вырос более чем на 1 п. п.",
        "q90_better": "Локальный Q90 снизился минимум на 1 п. п.",
        "singleton": "Отказы в одноэлементных группах",
    }
    with pd.ExcelWriter(HERE / "CM1_mixed.xlsx", engine="openpyxl") as writer:
        for sheet, key, frame in frames:
            if key not in ("direction", "noise", "examples"):
                frame.to_csv(root / (key + ".csv"), index=False)
            frame.rename(columns=headers).to_excel(
                writer, sheet_name=sheet, index=False
            )
            ws = writer.sheets[sheet]
            ws.freeze_panes = "C2"
            ws.auto_filter.ref = ws.dimensions
            for key, col in zip(frame.columns, ws.columns):
                ws.column_dimensions[col[0].column_letter].width = min(
                    65, max(9, max(len(str(c.value or "")) for c in col) + 1)
                )
                if key in ["base_q", "q", "base_local_Q90", "new_local_Q90", "c10"]:
                    for cell in col[1:]:
                        cell.number_format = "0.00%"
    print(sm.to_string(index=False), flush=True)


if __name__ == "__main__":
    from fixed_labels import run

    for i in IDS:
        run(i)
    publish()
