"""Package TD1 with the inherited, read-only inputs used by its reproducible entry point."""

from td1_runs import HERE, DEV, real_dir
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import argparse
from shutil import copy2


def files():
    root = HERE.parents[2]
    area = HERE.parent
    inputs = {
        p
        for p in HERE.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and ".pytest_cache" not in p.parts
        and ".ruff_cache" not in p.parts
    }
    for module in sys.modules.copy().values():
        loc = getattr(module, "__file__", None)
        if loc:
            p = Path(loc).resolve()
            if p.is_relative_to(root) and p.is_file():
                inputs.add(p)
    inputs.update(area.glob("v*/protocol.json"))
    inputs.update(
        [
            area / "pilot1/config.json",
            area / "source_csv.zip",
            area / "inventory.csv",
            area / "v12/requirements.txt",
            area / "v12_feature_trials/BASELINE_20.csv",
            area / "oracle_limits/locked.csv",
            area / "oracle_limits/tables/Причина потери.csv",
            area / "oracle_limits/tables/Свойства генераций.csv",
            area / "EV1_receipt2/INTAKE.md",
        ]
    )
    for i in range(1, 21):
        # Archived metrics only for the original cohort partition; subsequent runs use DEV exclusively.
        source = real_dir(i)
        inputs.update((source / "outer").glob(f"{i:02}_*.csv"))
        if i in DEV:
            inputs.update(
                [source / f"decisions/{i:02}.csv", source / f"labels/{i:02}.csv"]
            )
            if i > 12:
                inputs.add(area / f"EV1_receipt2/normalized/{i}.csv")
    return sorted(inputs), root


def package(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for f, name in [
        ("REPORT.md", "TD1_REPORT.md"),
        ("METHOD.md", "TD1_METHOD.md"),
        ("TD1.xlsx", "TD1.xlsx"),
    ]:
        copy2(HERE / f, dest / name)
    contents, root = files()
    with ZipFile(
        dest / "Project_cluster_TD1.zip", "w", ZIP_DEFLATED, compresslevel=6
    ) as z:
        manifest = []
        for p in contents:
            name = p.relative_to(root)
            data = p.read_bytes()
            z.writestr(str(name), data)
            manifest.append(f"{sha256(data).hexdigest()}  {name}")
        z.writestr("BUNDLE.sha256", "\n".join(manifest) + "\n")
    with ZipFile(dest / "Project_cluster_TD1.zip") as z:
        assert z.testzip() is None
    print(dest / "Project_cluster_TD1.zip")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("destination", type=Path)
    package(ap.parse_args().destination)
