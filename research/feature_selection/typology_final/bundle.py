"""Portable replay archive based on the frozen control and the ten authorized peer arrays."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import sys

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
ROOT = AREA.parents[1]
sys.path.insert(0, str(AREA / "dimensional_selection"))
from package_results import package as package_control


def pack(dest):
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "control.zip"
        package_control(base)
        from dimension_fit import IDS, real_dir
        with ZipFile(base) as old, ZipFile(dest, "w", ZIP_DEFLATED) as out:
            checks = []

            def add(name, data):
                out.writestr(name, data)
                checks.append(sha256(data).hexdigest() + "  " + name)

            for name in old.namelist():
                if name in ("SHA256SUMS", "RUN.txt") or "/typology_final/" in name:
                    continue
                add(name, old.read(name))
            for i in IDS:
                grid = real_dir(i) / f"grid/{i:02}.csv"
                if grid.relative_to(ROOT).as_posix() not in old.namelist():
                    add(grid.relative_to(ROOT).as_posix(), grid.read_bytes())
                for m in ["hyper", "multi"]:
                    for j in range(4, 16):
                        p = real_dir(i) / f"peers/{i:02}_{m}_{j:02}.npz"
                        add(p.relative_to(ROOT).as_posix(), p.read_bytes())
            for p in sorted(HERE.rglob("*")):
                if p.is_file() and all(
                    not n.startswith(".") and n != "__pycache__"
                    for n in p.relative_to(HERE).parts
                ):
                    add(p.relative_to(ROOT).as_posix(), p.read_bytes())
            add("RUN.txt", b"bash research/feature_selection/typology_final/RUN.sh\n")
            out.writestr("SHA256SUMS", "\n".join(checks) + "\n")


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
