"""Portable replay of the stable-link study and its archived control."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import sys

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
ROOT = AREA.parents[1]
sys.path.insert(0, str(AREA / "dimensional_selection"))
from package_results import package as historical_bundle


def pack(dest):
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "control.zip"
        historical_bundle(base)
        from dimension_fit import IDS, real_dir

        with ZipFile(base) as old, ZipFile(dest, "w", ZIP_DEFLATED) as out:
            hashes = {}

            def add(name, data):
                if name in hashes:
                    raise ValueError(f"Duplicate archive entry {name}")
                hashes[name] = sha256(data).hexdigest()
                out.writestr(name, data)

            for name in old.namelist():
                if name in {"RUN.txt", "SHA256SUMS"} or "/stable_links/" in name:
                    continue
                add(name, old.read(name))
            files = set((AREA / "typology_final").glob("*.py"))
            files.add(AREA / "typology_final/deployment.json")
            for i in IDS:
                for m in ("hyper", "multi"):
                    files.update(
                        real_dir(i) / f"peers/{i:02}_{m}_{b:02}.npz" for b in range(4)
                    )
            files.update(
                p
                for p in HERE.rglob("*")
                if p.is_file()
                and all(
                    not s.startswith(".") and s != "__pycache__"
                    for s in p.relative_to(HERE).parts
                )
            )
            for p in sorted(files):
                name = p.relative_to(ROOT).as_posix()
                if name not in hashes:
                    add(name, p.read_bytes())
            add(
                "RUN.txt",
                (
                    "Отчёт и запуск — research/feature_selection/stable_links/REPORT.md\n"
                    "Команда — bash research/feature_selection/stable_links/RUN.sh\n"
                ).encode(),
            )
            out.writestr(
                "SHA256SUMS",
                "".join(f"{digest}  {name}\n" for name, digest in hashes.items()),
            )


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
