"""Pack exact results, selected input CSVs and frozen dependencies for replay."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copy2
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from outcomes import HERE, AREA, cm, pd, ext, CONTROL


IDS, real_dir = cm.IDS, cm.real_dir


def pack(dest):
    root = HERE.parents[2]
    items = {
        p
        for p in HERE.rglob("*")
        if p.is_file()
        and all(
            not x.startswith(".") and x != "__pycache__"
            for x in p.relative_to(HERE).parts
        )
    }
    for m in sys.modules.copy().values():
        file = getattr(m, "__file__", None)
        if file and Path(file).resolve().is_relative_to(root):
            items.add(Path(file).resolve())
    items.update(AREA.glob("v*/protocol.json"))
    items.update(
        AREA / p
        for p in [
            "v12/requirements.txt",
            "pilot1/config.json",
            "type_definition/SPLIT.csv",
            "inventory.csv",
            "exhaustive_a/comparison.csv",
            "exhaustive_a/replays.csv",
            "cm1_expanded/tables/Сводка.csv",
            "cm1_expanded/tables/Сравнение.csv",
            "cm1_expanded/results/conditional.csv",
        ]
    )
    for i in (*IDS, CONTROL):
        original = ext.OUT / str(i)
        items.update(
            original / name for name in ("native.csv", "labels.csv", "coverage.csv")
        )
        items.update(
            original / f"{m}_{j:02}.csv" for m in ["hyper", "multi"] for j in range(2)
        )
    for i in IDS:
        directory = real_dir(i)
        for tag in [""] + [
            f"_{m}_{j:02}" for m in ["hyper", "multi"] for j in range(2)
        ]:
            p = directory / "B_candidates" / f"{i:02}{tag}.csv"
            items.add(p if p.exists() else directory / "B_bounds" / p.name)
        items.add(cm.OUT / str(i) / "native.csv")
        for model in ["hyper", "multi"]:
            for rep in range(2):
                items.add(cm.OUT / str(i) / f"{model}_{rep:02}.csv")
        items.update(
            directory / f"{section}/{i:02}.csv"
            for section in ["B_choices", "labels", "decisions"]
        )
        if i > 12:
            items.add(AREA / f"EV1_receipt2/normalized/{i}.csv")
        for m in ["hyper", "multi"]:
            items.update(directory / f"outer/{i:02}_{m}_{j:02}.csv" for j in range(2))
    buf = BytesIO()
    inv = pd.read_csv(AREA / "inventory.csv")
    with (
        ZipFile(AREA / "source_csv.zip") as archive,
        ZipFile(buf, "w", ZIP_DEFLATED) as subset,
    ):
        for i in IDS:
            if i <= 12:
                name = inv.iloc[i - 1].source
                subset.writestr(name, archive.read(name))
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest / "Project_cluster_CM1_2.zip", "w", ZIP_DEFLATED) as z:
        checks = []

        def add(p, data):
            name = p.relative_to(root).as_posix()
            z.writestr(name, data)
            checks.append(sha256(data).hexdigest() + "  " + name)

        for p in sorted(items):
            add(p, p.read_bytes())
        add(AREA / "source_csv.zip", buf.getvalue())
        z.writestr("SHA256SUMS", "\n".join(checks) + "\n")
        z.writestr(
            "RUN.txt",
            "Python dependencies: research/feature_selection/v12/requirements.txt\nRun: sh research/feature_selection/cm1_sufficient/RUN.sh\n",
        )
    for s, target in [("CM1_2.xlsx", "CM1_2.xlsx"), ("REPORT.md", "CM1_2_REPORT.md")]:
        copy2(HERE / s, dest / target)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
