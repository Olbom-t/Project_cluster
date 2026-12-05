"""Bundle this study with the files used by its frozen code and historical inputs."""

import csv
import hashlib
import io
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
ROOT = AREA.parents[1]


def package(target):
    files = set()

    def track(event, args):
        if event == "open" and isinstance(args[0], str):
            p = Path(args[0])
            if p.is_absolute() and p.is_relative_to(ROOT) and p.suffix in {".csv", ".json", ".zip"}:
                files.add(p)

    sys.addaudithook(track)
    from dimension_fit import IDS, load, real_dir, sources
    import selection_api
    from outcomes import Draw
    import nomination_check
    import publish_dimensions

    files.update(p for p in HERE.rglob("*") if p.is_file()
                 and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(HERE).parts))
    with (AREA / "inventory.csv").open() as f:
        inventory = list(csv.DictReader(f))
    for i in IDS:
        load(i)
        dr = Draw(i, "native")
        sources(i, dr.cfg)
        base = real_dir(i)
        for group in ("decisions", "labels"):
            files.add(base / group / f"{i:02}.csv")
        files.update(base / "outer" / f"{i:02}_{model}_{j:02}.csv"
                     for model in ["hyper", "multi"] for j in range(16))
        files.update(AREA / f"cm1_expanded/results/{i}/{name}.csv" for name in ("coverage", "labels"))

    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name).resolve()
            if path.is_relative_to(ROOT) and path.suffix == ".py":
                files.add(path)
    files.update(AREA / name for name in [
        "exhaustive_a/summary.csv", "cm1_mixed/results/summary.csv",
        "cm1_sufficient/tables/Сводка.csv", "target_tv/tables/Кандидат и база.csv",
    ])
    files.update(AREA.glob("v*/protocol.json"))
    files.discard(AREA / "source_csv.zip")
    # Keep only ballots from the study in the historical input archive.
    ballot = io.BytesIO()
    with ZipFile(AREA / "source_csv.zip") as original, ZipFile(ballot, "w", ZIP_DEFLATED) as sub:
        for i in IDS:
            if i <= 12:
                name = inventory[i-1]["source"]
                sub.writestr(name, original.read(name))
    files.discard(AREA / "source_csv.zip")
    hashes = []
    with ZipFile(target, "w", ZIP_DEFLATED) as bundle:
        def add(name, data):
            bundle.writestr(name, data)
            hashes.append(hashlib.sha256(data).hexdigest() + "  " + name)
        for path in sorted(files):
            add(path.relative_to(ROOT).as_posix(), path.read_bytes())
        add((AREA / "source_csv.zip").relative_to(ROOT).as_posix(), ballot.getvalue())
        add("RUN.txt", ("См. research/feature_selection/dimensional_selection/REPORT.md и METHOD.md.\n"
                        "Воспроизведение: bash research/feature_selection/dimensional_selection/RUN.sh\n"
                        "Версии зависимостей — environment.json в том же каталоге.\n").encode())
        bundle.writestr("SHA256SUMS", "\n".join(hashes) + "\n")

if __name__ == "__main__":
    package(Path(sys.argv[1]))
