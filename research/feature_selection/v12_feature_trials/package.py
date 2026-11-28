"""Create a standalone results delivery with the original mathematical core."""

from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
import shutil, sys
import tarfile

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
BASE = ROOT.parent


def members(manifest):
    for line in manifest.read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        yield checksum, name


def package(out):
    out.mkdir(parents=True, exist_ok=True)
    deliver = sorted(
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and not {"scratch_cache", "__pycache__"}.intersection(p.parts)
        and p.name != "SHA256SUMS"
    )
    manifest = ROOT / "SHA256SUMS"
    manifest.write_text(
        "".join(
            f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n"
            for p in deliver
        )
    )
    allfiles = {p for p in deliver + [manifest]}
    archive = BASE / "validation_12/CORE_SHA256SUMS"
    for checksum, name in members(archive):
        path = PROJECT.parent / name
        assert sha256(path.read_bytes()).hexdigest() == checksum, name
        allfiles.add(path)
    hist = BASE / "EV1_receipt2/SHA256SUMS"
    for checksum, name in members(hist):
        path = hist.parent / name
        assert sha256(path.read_bytes()).hexdigest() == checksum, name
        allfiles.add(path)
    allfiles.add(hist)
    allfiles.update(p for p in (BASE / "validation_12").glob("*") if p.is_file())
    allfiles.add(BASE / "v13/tables/Отказы 12.csv")
    small = out / "Project_cluster_FS12-D.zip"
    chapter = sorted(deliver + [manifest])
    with ZipFile(small, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for path in chapter:
            z.write(path, path.relative_to(PROJECT.parent))
    with ZipFile(small) as z:
        assert z.testzip() is None and len(z.namelist()) == len(chapter)
    final = out / "Project_cluster_FS12-D.tar.xz"
    with tarfile.open(final, "w:xz", preset=3, format=tarfile.GNU_FORMAT) as bundle:
        for path in sorted(allfiles):
            bundle.add(
                path, arcname=str(path.relative_to(PROJECT.parent)), recursive=False
            )
    shutil.copy2(ROOT / "FS12-D.xlsx", out / "FS12-D.xlsx")
    shutil.copy2(ROOT / "REPORT.md", out / "FS12-D_REPORT.md")
    shutil.copy2(ROOT / "METHOD.md", out / "FS12-D_METHOD.md")
    print(
        f"{len(allfiles)} files; {final.stat().st_size} bytes; SHA256 {sha256(final.read_bytes()).hexdigest()}"
    )


if __name__ == "__main__":
    package(Path(sys.argv[1]))
