import argparse,os,subprocess,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);ap.add_argument('keys',nargs='*')
    args=ap.parse_args();index=pd.read_csv(ROOT.parent/'inventory.csv')
    for key in args.keys or [f'{k+1:02}' for k in range(len(index))]:
        subprocess.run([sys.executable,str(ROOT/'run.py'),str(args.tables/index.iloc[int(key)-1].source),
            str(ROOT/'results'/key)],check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
