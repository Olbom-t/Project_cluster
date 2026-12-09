from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
AREA=HERE.parent
sys.path.insert(0,str(AREA/'soft_full'))
from experiment_soft import load,old,quality,margins,chance,data_draw,CACHE,details
from structure12 import evaluate_outer,setting,key
sys.path.insert(0,str(AREA/'robust_code'))
sys.path.insert(0,str(AREA/'robust_tv'))
from noise_tree import fit as initial
from tv_tree import fit as tv,cut

def seed(model,j):
    return 1626090700 + 100000*(model=='multi') + j
