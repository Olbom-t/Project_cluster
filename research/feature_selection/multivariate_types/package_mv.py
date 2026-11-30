from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
from shutil import copy2
from previous import HERE


def package(dest):
    root = HERE.parents[2]
    base = HERE.parent
    sources = {
        p
        for p in HERE.rglob("*")
        if p.is_file()
        and not any(
            i.startswith(".") or i == "__pycache__" for i in p.relative_to(HERE).parts
        )
    }
    for m in sys.modules.copy().values():
        name = getattr(m, "__file__", None)
        if name and Path(name).resolve().is_relative_to(root):
            sources.add(Path(name).resolve())
    sources.update(base.glob("v*/protocol.json"))
    sources.update(
        [
            base / "pilot1/config.json",
            base / "v12/requirements.txt",
            base / "type_definition/SPLIT.csv",
            base / "oracle_limits/locked.csv",
        ]
    )
    dest.mkdir(exist_ok=True, parents=True)
    with ZipFile(dest / "Project_cluster_MV1.zip", "w", ZIP_DEFLATED) as z:
        sums = []
        for p in sorted(sources):
            data = p.read_bytes()
            name = str(p.relative_to(root))
            sums.append(sha256(data).hexdigest() + "  " + name)
            z.writestr(name, data)
        z.writestr("SHA256SUMS", "\n".join(sums) + "\n")
    for source, target in [
        ("MV1.xlsx", "MV1.xlsx"),
        ("REPORT.md", "MV1_REPORT.md"),
        ("METHOD.md", "MV1_METHOD.md"),
    ]:
        copy2(HERE / source, dest / target)


if __name__ == "__main__":
    package(Path(sys.argv[1]))
