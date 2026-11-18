"""Independent all-fit-pair branch-and-bound certificate at the pilot size."""
import argparse
from math import ceil, comb
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from core import CFG, HERE, aggregate, codes, distances, read_file, save_table, split_tik
from selection import loss_score, order_key


def certify(p,m,seed_set):
    start=perf_counter()
    n,d=p.shape
    i,j=np.triu_indices(n,1)
    delta=np.ascontiguousarray((p[i]-p[j]).T)
    pos=delta.clip(min=0)
    neg=(-delta).clip(min=0)
    del delta
    total_pairs=len(i)
    # Large individual changes first make opposite signs detectable early.
    order=np.argsort(-(pos.mean(1)+neg.mean(1)),kind='stable')
    size_r=d-m
    r=[k for k in range(d) if k not in seed_set]
    best=tuple(sorted(seed_set))
    incumbent=loss_score(pos[r].sum(0),neg[r].sum(0))
    initial_score=incumbent
    evaluated=0
    pruned=0
    visited=0
    max_exceedances=total_pairs-ceil(CFG['loss_quantile']*total_pairs)

    def visit(start_idx,removed,ps,ns):
        nonlocal evaluated,pruned,visited,incumbent,best
        visited+=1
        need=size_r-len(removed)
        if len(removed)>=2:
            threshold=incumbent[0]+2e-12
            if np.count_nonzero((ps>threshold)&(ns>threshold))>max_exceedances:
                pruned+=comb(d-start_idx,need)
                return
        if need==0:
            evaluated+=1
            s=tuple(k for k in range(d) if k not in removed)
            score=loss_score(ps,ns)
            if order_key(score,s)<order_key(incumbent,best):
                best,incumbent=s,score
            return
        for t in range(start_idx,d-need+1):
            k=order[t]
            visit(t+1,removed+(k,),ps+pos[k],ns+neg[k])

    visit(0,(),np.zeros(total_pairs),np.zeros(total_pairs))
    assert evaluated+pruned==comb(d,m)
    return dict(size=m,candidates=comb(d,m),pairs=total_pairs,initial=codes(seed_set),
                initial_q95=initial_score[0],initial_mean=initial_score[1],selected=codes(best),
                q95=incumbent[0],mean=incumbent[1],scored_leaves=evaluated,
                skipped_leaves_by_bound=pruned,visited_nodes=visited,seconds=perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    args=parser.parse_args()
    for key,file in CFG['datasets'].items():
        out=args.out/key
        df,_,x,_=read_file(args.tables/file)
        p=x[split_tik(df)=='fit']
        d=p.shape[1]
        paths=pd.read_csv(out/'fit_paths.csv',dtype={'selected':str})
        rows=[]
        probe=x[split_tik(df)=='probe']
        validation=distances(probe,'TV')
        for m in range(1,d-1):
            s=paths[(paths['size']==m)&(paths.search=='exact')].iloc[0]
            seed_set=tuple(int(i)-1 for i in s.selected.split())
            row=certify(p,m,seed_set)
            if d==4:
                assert row['selected']==s.selected and abs(row['q95']-s.q95_loss)<1e-10
            chosen=tuple(int(code)-1 for code in row['selected'].split())
            loss=np.maximum(0,validation-distances(aggregate(probe,chosen),'TV'))
            row['probe_q95']=np.quantile(loss,.95,method='inverted_cdf')
            row['probe_mean']=loss.mean()
            rows.append(row)
        save_table(out,'all_pair_certificate',rows)
        print(key,rows,flush=True)


if __name__=='__main__':
    main()
