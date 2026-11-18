import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PILOT=HERE.parent/'pilot1'
sys.path.insert(0,str(PILOT))
from core import read_file, distances, aggregate, codes, digest
from selection import filter_sets
CFG=json.loads((HERE/'config.json').read_text())
FILES=json.loads((PILOT/'config.json').read_text())['datasets']
TOL=1e-12


def mask(s):
    return sum(1<<int(j) for j in s)


def parts(k,d):
    return tuple(j for j in range(d) if k & (1<<j))


def write(path, rows):
    pd.DataFrame(rows).to_csv(path,index=False,encoding='utf-8-sig', float_format='%.12g')


def exact_neighbours(x, h):
    # At distance ties choose lowest source-row index, exactly as in pilot 1.
    from scipy.spatial import cKDTree
    tree=cKDTree(x)
    di,ix=tree.query(x,k=h+2,p=1)
    out=np.empty((len(x),h),dtype=int)
    for i,(v,idx) in enumerate(zip(di,ix)):
        if round(v[-1]/2,12)==round(v[-2]/2,12):
            idx=np.asarray(tree.query_ball_point(x[i],v[-1]+3*TOL,p=1))
        idx=idx[idx!=i]
        dx=np.round(0.5*np.abs(x[idx]-x[i]).sum(axis=1),12)
        out[i]=idx[np.lexsort((idx,dx))[:h]]
    return out


def local_score(near,x):
    from core import overlap
    return overlap(near,exact_neighbours(x,CFG['local_h']),CFG['local_h'])
