"""Execute each locked comparison as a separate, resource-measured process."""
import os
import subprocess
from freeze import main as freeze
from study import *

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);args=ap.parse_args()
    freeze()
    cfg=json.loads((HERE/'protocol.json').read_text())
    for key in cfg['transfer_files']:
        command=[sys.executable,str(HERE/'transfer.py'),str(args.tables.resolve()),key]
        subprocess.run(command,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                                                    PYTHONDONTWRITEBYTECODE='1'))
