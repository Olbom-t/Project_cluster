"""Assign precincts from a ballot count CSV and report paired replay reliability."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from multiscale import fit_counts, old
from dimension_fit import chance, margins


def assign(counts, names, keys, seed_id=401):
    names = list(names)
    keys = keys[['source_line', 'uik']].reset_index(drop=True)
    if len(keys) != len(counts) or keys.isna().any().any() or keys.source_line.duplicated().any():
        raise ValueError('Each precinct needs a unique source line and a precinct identifier')
    canonical, order = old.canonical(counts,names)
    full_tv, tree, _, k, _ = fit_counts(counts)
    y = tree.cut(k)
    margin = margins(full_tv, y)
    result = keys.assign(group=y+1, margin=np.where(np.isfinite(margin),margin,np.nan),
                         singleton=np.bincount(y)[y]==1)
    for h,model in enumerate(('hyper','multi')):
        peers = []
        for rep in range(4,8):
            seed = 962070000 + 1000*seed_id + 100000*h + rep
            x = old.draw(canonical,seed,model)[:,np.argsort(order)]
            _, replicate, _, new_k, _ = fit_counts(x)
            _,peer,_ = chance(y,replicate.cut(new_k),114500+rep)
            peers.append(peer)
        result[['J_H','J_M'][h]] = np.mean(peers,axis=0)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed-id',type=int,default=401)
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    votes = frame.drop(columns=['source_line','uik'])
    assign(votes.to_numpy(),votes.columns,frame,args.seed_id).to_csv(args.output,index=False)
