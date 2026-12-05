"""Export the validation, reference snapshots and the pinned runtime dependencies."""

import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
ROOT = AREA.parents[1]


def pack(destination):
    files = set()

    def track(event, args):
        if event == "open" and isinstance(args[0], str):
            p = Path(args[0])
            if (
                p.is_absolute()
                and p.is_relative_to(ROOT)
                and p.suffix in {".csv", ".json", ".zip"}
            ):
                files.add(p)

    sys.addaudithook(track)
    import run

    assert run.HERE == HERE
    files.update(
        p
        for p in HERE.rglob("*")
        if p.is_file()
        and all(
            not n.startswith(".") and n != "__pycache__"
            for n in p.relative_to(HERE).parts
        )
    )
    files.update(
        AREA / "dimensional_selection" / n
        for n in ["PROTOCOL.md", "METHOD.md", "environment.json"]
    )
    files.update((AREA / "dimensional_selection").glob("*.py"))
    for m in list(sys.modules.values()):
        src = getattr(m, "__file__", None)
        if src:
            src = Path(src).resolve()
            if src.is_relative_to(ROOT) and src.suffix == ".py":
                files.add(src)
    files.update(
        AREA / k
        for k in [
            "inventory.csv",
            "source_csv.zip",
            "EV1_receipt2/external_sources.csv",
            "EV1_receipt2/registry.csv",
            "EV1_receipt2/reference/2024.csv.zip",
            "EV1_receipt2/reference/2021.csv.zip",
        ]
    )
    with ZipFile(destination, "w", ZIP_DEFLATED) as z:
        lines = []
        for p in sorted(files):
            b = p.read_bytes()
            s = p.relative_to(ROOT).as_posix()
            z.writestr(s, b)
            lines.append(hashlib.sha256(b).hexdigest() + "  " + s)
        z.writestr("SHA256SUMS", "\n".join(lines) + "\n")
        z.writestr(
            "RUN.txt", "bash research/feature_selection/dimensional_validation/RUN.sh\n"
        )


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
