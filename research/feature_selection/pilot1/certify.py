"""Exact branch-and-bound certificate using all precinct pairs."""
from math import ceil, comb
from time import perf_counter
import numpy as np
from core import CFG, codes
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


