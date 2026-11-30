from verify import verify, ROOT, sha256, ZipFile
from zipfile import ZIP_DEFLATED
from pathlib import Path
import shutil, sys


def release(out):
    verify()
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(
        f
        for f in ROOT.rglob("*")
        if f.is_file() and "__pycache__" not in f.parts and f.name != "SHA256SUMS"
    )
    manifest = ROOT / "SHA256SUMS"
    manifest.write_text(
        "".join(
            f"{sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n"
            for f in files
        )
    )
    dst = out / "Project_cluster_OL1.zip"
    with ZipFile(dst, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for f in files + [manifest]:
            z.write(f, f.relative_to(ROOT.parents[3]))
    with ZipFile(dst) as z:
        assert z.testzip() is None
    for src, public in [
        ("Oracle_limits.xlsx", "OL1.xlsx"),
        ("REPORT.md", "OL1_REPORT.md"),
        ("METHOD.md", "OL1_METHOD.md"),
    ]:
        shutil.copy2(ROOT / src, out / public)
    print(dst.stat().st_size, "bytes", sha256(dst.read_bytes()).hexdigest())


if __name__ == "__main__":
    release(Path(sys.argv[1]))
