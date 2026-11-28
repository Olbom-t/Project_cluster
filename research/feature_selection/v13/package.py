from verify import verify,ROOT
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import shutil,sys
def package(output):
    verify()
    files=sorted(f for f in ROOT.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.name!='SHA256SUMS')
    check=ROOT/'SHA256SUMS'
    check.write_text(''.join(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n' for p in files))
    output.mkdir(parents=True,exist_ok=True)
    dest=output/'Project_cluster_13_1D.zip'
    with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for p in [*files,check]:z.write(p,Path('Project_cluster/research/feature_selection/v13')/p.relative_to(ROOT))
    with ZipFile(dest) as z:assert z.testzip() is None
    shutil.copy2(ROOT/'AUDIT_13.xlsx',output/'AUDIT_13.xlsx')
    shutil.copy2(ROOT/'REPORT.md',output/'REPORT_13_1D.md')
    print(dest,dest.stat().st_size,sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':package(Path(sys.argv[1]))
