"""Pack exact results, selected input CSVs and frozen dependencies for replay."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copy2
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from inputs import HERE, AREA, IDS, real_dir, pd
import replay  # load the frozen implementation used for the archive dependency list


def pack(dest):
    root = HERE.parents[2]
    items = {p for p in HERE.iterdir() if p.is_file()}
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
        ]
    )
    for i in IDS:
        directory = real_dir(i)
        items.update(
            directory / f"{section}/{i:02}.csv"
            for section in ["B_screen", "labels", "decisions"]
        )
        if i <= 12:
            items.add(AREA / f"v11/results/historical_candidates/{i:02}.csv")
        else:
            items.update(
                [AREA / f"EV1_receipt2/normalized/{i}.csv", directory / f"A/{i:02}.csv"]
            )
        for m in ["hyper", "multi"]:
            items.update(directory / f"outer/{i:02}_{m}_{j:02}.csv" for j in range(16))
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
    with ZipFile(dest / "Project_cluster_GA1.zip", "w", ZIP_DEFLATED) as z:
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
            "Python dependencies: research/feature_selection/v12/requirements.txt\nRun: sh research/feature_selection/exhaustive_a/RUN.sh\n",
        )
    for s, target in [("GA1.xlsx", "GA1.xlsx"), ("REPORT.md", "GA1_REPORT.md")]:
        copy2(HERE / s, dest / target)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
