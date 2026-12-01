from run_tv import HERE, DEV, real_dir
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
from shutil import copy2


def pack(dest):
    area = HERE.parent
    repo = HERE.parents[2]
    items = {
        p
        for p in HERE.rglob("*")
        if p.is_file()
        and not any(
            i.startswith(".") or i == "__pycache__" for i in p.relative_to(HERE).parts
        )
    }
    for mod in sys.modules.copy().values():
        loc = getattr(mod, "__file__", None)
        if loc and Path(loc).resolve().is_relative_to(repo):
            items.add(Path(loc).resolve())
    items.update(area.glob("v*/protocol.json"))
    items.update(
        area / s
        for s in [
            "pilot1/config.json",
            "v12/requirements.txt",
            "type_definition/SPLIT.csv",
            "source_csv.zip",
            "inventory.csv",
        ]
    )
    for i in DEV:
        base = real_dir(i)
        items.update(
            base / f"{section}/{i:02}.csv"
            for section in ["grid", "groups", "labels", "decisions"]
        )
        for m in ["hyper", "multi"]:
            items.update(base / f"outer/{i:02}_{m}_{j:02}.csv" for j in range(16))
        if i > 12:
            items.add(area / f"EV1_receipt2/normalized/{i}.csv")
        items.update(
            p
            for p in [
                area / f"v13/results/bounds/{i:02}.csv",
                area / f"v13/results/alternatives/{i:02}.csv",
            ]
            if p.exists()
        )
    dest.mkdir(exist_ok=True, parents=True)
    with ZipFile(dest / "Project_cluster_TV1.zip", "w", ZIP_DEFLATED) as z:
        manifest = []
        for p in sorted(items):
            data = p.read_bytes()
            name = str(p.relative_to(repo))
            z.writestr(name, data)
            manifest.append(sha256(data).hexdigest() + "  " + name)
        z.writestr("SHA256SUMS", "\n".join(manifest) + "\n")
    for s, target in [
        ("TV1.xlsx", "TV1.xlsx"),
        ("REPORT.md", "TV1_REPORT.md"),
        ("METHOD.md", "TV1_METHOD.md"),
    ]:
        copy2(HERE / s, dest / target)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
