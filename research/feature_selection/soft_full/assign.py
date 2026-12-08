"""Assign a named full ballot CSV using soft TV medoids."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from fuzzy_tv import fit_counts
from dimension_fit import margins


def assign(frame):
    keys = frame[['source_line','uik']].reset_index(drop=True)
    if keys.isna().any().any() or keys.source_line.duplicated().any():
        raise ValueError('A source line and precinct identifier are required for every row')
    votes = frame.drop(columns=keys.columns)
    F,solution = fit_counts(votes.to_numpy())
    u = solution.membership
    margin = margins(F,solution.labels) if u.shape[1]>1 else np.full(len(u),np.nan)
    records = keys.assign(group=solution.labels+1,u_max=u.max(axis=1),
                          margin=np.where(np.isfinite(margin),margin,np.nan),
                          confident=(u.max(axis=1)>.5)&(margin>0))
    return pd.concat([records,pd.DataFrame(u,columns=[f'u_{g+1}' for g in range(u.shape[1])])],axis=1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    assign(pd.read_csv(args.input)).to_csv(args.output,index=False)
