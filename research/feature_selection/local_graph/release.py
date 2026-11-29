"""Archive the research outputs as an overlay on Project_cluster commit 655ce2f."""

from pathlib import Path
import hashlib, shutil, sys
from zipfile import ZipFile, ZIP_DEFLATED
from verify import verify

HERE = Path(__file__).resolve().parent


def release(out):
    verify()
    root = HERE.parents[2]
    files = sorted(
        x
        for x in HERE.rglob("*")
        if x.is_file() and "__pycache__" not in x.parts and x.name != "SHA256SUMS"
    )
    manifest = HERE / "SHA256SUMS"
    digest = lambda x: hashlib.sha256(x.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{digest(x)}  {x.relative_to(HERE)}\n" for x in files))
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(out / "Project_cluster_LG1-D.zip", "w", ZIP_DEFLATED) as z:
        for x in files + [manifest]:
            z.write(x, x.relative_to(root.parent))
    with ZipFile(out / "Project_cluster_LG1-D.zip") as z:
        assert z.testzip() is None
    for source, target in [
        ("REPORT.md", "LG1-D_REPORT.md"),
        ("METHOD.md", "LG1-D_METHOD.md"),
        ("Local_graph.xlsx", "LG1-D.xlsx"),
    ]:
        shutil.copy2(HERE / source, out / target)
    print(
        "Verified",
        len(files),
        "files. ZIP size",
        (out / "Project_cluster_LG1-D.zip").stat().st_size,
    )


if __name__ == "__main__":
    release(Path(sys.argv[1]))
