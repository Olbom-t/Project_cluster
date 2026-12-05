"""Validate the four reserved ballots and keep a row-level provenance trail."""

import csv
import hashlib
import io
import re
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
FILES = {
    21: "Астраханская область_дума",
    22: "Астраханская область_президент",
    23: "Белгородская область_дума",
    24: "Белгородская область_президент",
}


def run():
    reference = {}
    registry, rows, maps, percent, discrepancies = [], [], [], [], []
    previous = set(pd.read_csv(AREA / "inventory.csv").region) | {
        f.split("_")[0] for f in pd.read_csv(AREA / "EV1_receipt2/registry.csv").file
    }
    for year in (2021, 2024):
        path = AREA / f"EV1_receipt2/reference/{year}.csv.zip"
        known = pd.read_csv(AREA / "EV1_receipt2/external_sources.csv").query(
            "year==@year"
        )
        assert hashlib.sha256(path.read_bytes()).hexdigest() in set(
            known.sha256_public_zip
        )
        with ZipFile(path) as z, z.open(f"{year}.csv") as raw:
            for r in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")):
                if r["region"] in {n.split("_")[0] for n in FILES.values()}:
                    key = (year, r["region"], r["uik"])
                    assert key not in reference
                    reference[key] = r
    with ZipFile(AREA / "source_csv.zip") as z:
        for i, name in FILES.items():
            path = HERE / "original" / (name + ".csv")
            region, kind = name.split("_")
            assert region not in previous
            pres = kind == "президент"
            year = 2024 if pres else 2021
            header, *records = list(
                csv.reader(path.open(encoding="cp1251"), delimiter=";")
            )
            template_file = next(
                n for n in z.namelist() if n.endswith("_" + kind + ".csv")
            )
            template = next(
                csv.reader(
                    io.StringIO(z.read(template_file).decode("cp1251")), delimiter=";"
                )
            )
            assert header == (template + [""] if pres else template)
            idx = 2 if pres else 3
            header_out = ["region", *template] if pres else template
            order = (
                [*range(15), 15, 17, 19, 21, 16, 18, 20, 22]
                if pres
                else list(range(len(template)))
            )
            maps.extend(
                dict(
                    id=i,
                    input_column=a + 1,
                    source_header=header[a],
                    normalized_column=b + 1,
                    field=header_out[b],
                )
                for b, a in enumerate(order)
            )
            d = 4 if pres else 14
            fields = header_out[idx + 1 : idx + 13 + d]
            seen = set()
            data = []
            pct0 = len(percent)
            for line, raw in enumerate(records, 2):
                assert len(raw) == len(header)
                rr = [raw[a] for a in order]
                uik = rr[idx]
                assert (
                    rr[0] == region
                    and re.fullmatch(r"УИК №\s*\d+", uik)
                    and uik not in seen
                )
                seen.add(uik)
                c = list(map(int, rr[idx + 1 : idx + 13]))
                v = list(map(int, rr[idx + 13 : idx + 13 + d]))
                assert min(c + v) >= 0 and c[1] == sum(c[2:6]) + c[10] - c[11]
                assert sum(c[6:8]) == sum(c[8:10]) and c[9] == sum(v) and c[9] > 0
                ref = reference[(year, region, uik)]
                assert all(int(ref[k]) == val for k, val in zip(fields[12:], v))
                control_delta = [
                    k for k, val in zip(fields[:12], c) if int(ref[k]) != val
                ]
                discrepancies.extend(
                    dict(
                        id=i,
                        source_line=line,
                        uik=uik,
                        field=k,
                        received=v0,
                        reference=int(ref[k]),
                    )
                    for k, v0 in zip(fields[:12], c)
                    if k in control_delta
                )
                rows.append(
                    dict(
                        id=i,
                        source_line=line,
                        uik=uik,
                        status="включена",
                        reference_votes_match=True,
                        control_differences=" | ".join(control_delta),
                    )
                )
                data.append([line, uik, *v])
                if pres:
                    for j, (s, num) in enumerate(zip(rr[-4:], v)):
                        actual = 100 * num / (c[8] + c[9])
                        try:
                            issue = (
                                "расхождение"
                                if abs(float(s.replace(",", ".")) - actual) > 0.00500001
                                else ""
                            )
                        except ValueError:
                            issue = "нечисловая запись"
                        if issue:
                            percent.append(
                                dict(
                                    id=i,
                                    line=line,
                                    position=j + 1,
                                    raw=s,
                                    calculated=actual,
                                    issue=issue,
                                )
                            )
            folder = HERE / "normalized"
            folder.mkdir(exist_ok=True)
            out = folder / f"{i}.csv"
            pd.DataFrame(data, columns=["source_line", "uik", *fields[12:]]).to_csv(
                out, index=False
            )
            registry.append(
                dict(
                    id=i,
                    file=path.name,
                    year=year,
                    role="validation_only",
                    rows=len(records),
                    eligible=len(data),
                    features=d,
                    votes=sum(sum(row[2:]) for row in data),
                    out_of_receipt=sum(k[:2] == (year, region) for k in reference)
                    - len(data),
                    control_differences=sum(
                        r["id"] == i and bool(r["control_differences"]) for r in rows
                    ),
                    percent_issues=len(percent) - pct0,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    normalized_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                )
            )
    for name, obj in [
        ("registry", registry),
        ("row_audit", rows),
        ("column_map", maps),
        ("percent_audit", percent),
        ("control_differences", discrepancies),
    ]:
        pd.DataFrame(obj).to_csv(HERE / (name + ".csv"), index=False)
    print(pd.DataFrame(registry).iloc[:, :11].to_string(index=False))


if __name__ == "__main__":
    run()
