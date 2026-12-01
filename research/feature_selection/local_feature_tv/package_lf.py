"""Bundle LF1 with the source files and frozen baseline artifacts used by RUN.sh."""

import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
from shutil import copy2
from experiment import DEV, HERE, real_dir


def pack(dest):
    area, repo = HERE.parent, HERE.parents[2]
    items = {
        fp
        for fp in HERE.rglob("*")
        if fp.is_file()
        and all(
            not p.startswith(".") and p != "__pycache__"
            for p in fp.relative_to(HERE).parts
        )
    }
    for module in sys.modules.copy().values():
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve().is_relative_to(repo):
            items.add(Path(file).resolve())
    items.update(area.glob("v*/protocol.json"))
    for name in [
        "pilot1/config.json",
        "type_definition/SPLIT.csv",
        "v12/requirements.txt",
        "target_tv/REPORT.md",
        "source_csv.zip",
        "inventory.csv",
    ]:
        items.add(area / name)
    for i in DEV:
        base = real_dir(i)
        items.add(area / f"v12_feature_trials/results/effects/{i:02}.csv")
        if i > 12:
            items.add(area / f"EV1_receipt2/normalized/{i}.csv")
        for section in ["labels", "decisions"]:
            items.add(base / f"{section}/{i:02}.csv")
        for m in ["hyper", "multi"]:
            for path in (HERE / f"results/{i:02}").glob(f"{m}_*.csv"):
                items.add(base / f"outer/{i:02}_{path.name}")
    dest.mkdir(exist_ok=True, parents=True)
    with ZipFile(dest / "Project_cluster_LF1.zip", "w", ZIP_DEFLATED) as z:
        manifest = []
        for p in sorted(items):
            data = p.read_bytes()
            name = p.relative_to(repo).as_posix()
            z.writestr(name, data)
            manifest.append(sha256(data).hexdigest() + "  " + name)
        z.writestr("SHA256SUMS", "\n".join(manifest) + "\n")
    for s, target in [("LF1.xlsx", "LF1.xlsx"), ("REPORT.md", "LF1_REPORT.md")]:
        copy2(HERE / s, dest / target)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
