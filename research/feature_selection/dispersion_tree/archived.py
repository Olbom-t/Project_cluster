from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
AREA=HERE.parent
sys.path.insert(0,str(AREA/'soft_full'))
from experiment_soft import load,old,quality,chance,details,data_draw,outer_seed,margins
from fast_tv import compact_geometry

def archive(i):
    return AREA/('robust_code/7' if i==7 else f'boundary_shift/{i}')
