"""Resume the frozen first-receipt driver on the second-receipt normalized files."""
import sys
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

D=Path(__file__).resolve().parent
FIRST=D.parent/'EV1_results'
sys.path.insert(0,str(FIRST))
import evaluate_ev1 as ev
ev.ROOT=D
for module in (ev.study,ev.features12,ev.replay12,ev.diagnostics12):
    module.OUT=D/'runs'

def run():
    assert (D/'normalized/14.csv').read_bytes()==(FIRST/'normalized/14.csv').read_bytes()
    output=D/'runs'
    for p in (FIRST/'runs').rglob('14*'):
        if p.is_file():
            dest=output/p.relative_to(FIRST/'runs')
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copy2(p,dest)
    ids=[13,15,16,17,18,19,20]
    with ProcessPoolExecutor(2) as pool:
        def batch(tasks):
            futures={pool.submit(ev.task,t):t for t in tasks}
            for f in as_completed(futures):
                try: print(f.result(),flush=True)
                except Exception as e: print('FAILED',futures[f],repr(e),flush=True)
        batch((i,None,0) for i in ids if not (output/'timing'/f'{i}.csv').exists())
        batch((i,m,j) for j in range(32) for i in ids for m in ('hyper','multi')
              if (output/'timing'/f'{i}.csv').exists() and not (output/'timing'/f'{i}_{m}_{j:02}.csv').exists())
    missing=[f'{i}_{m}_{j:02}' for i in range(13,21) for m in ('hyper','multi') for j in range(32)
             if not (output/'timing'/f'{i}_{m}_{j:02}.csv').exists()]
    if missing: raise RuntimeError(f'{len(missing)} missing: {missing[:8]}')

if __name__=='__main__':run()
