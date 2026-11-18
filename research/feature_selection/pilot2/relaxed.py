"""Audit the geometric filters by evaluating wider allowances on the same complete arrays."""
import argparse
from pathlib import Path

import pandas as pd

from shared import HERE, FILES, CFG, TOL, aggregate, parts, read_file, write
from trees import Cuts, PairGraph, propose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables', type=Path, required=True)
    args = parser.parse_args()
    for key, filename in FILES.items():
        _, _, p, _ = read_file(args.tables/filename)
        n, d = p.shape
        full = 2**d-1
        directory = HERE/'results'/key
        geometry = pd.read_csv(directory/'geometry.csv')
        geometry = geometry[geometry['repr']=='pool']
        existing = pd.read_csv(directory/'partitions.csv')
        records = {int(row['mask']):row.to_dict() for _,row in
                   existing[(existing['mode']=='auto') & (existing.representation=='pool')].iterrows()}
        graph = PairGraph(p)
        for value in geometry['mask']:
            if value not in records:
                records[value] = Cuts(graph, aggregate(p, parts(value,d)),primary_only=True).brief()
        variants = [{'mask':s, **{k:r[k] for k in ('k','singletons','utility','coverage')}}
                    for s,r in records.items()]
        write(directory/'relaxed_partitions.csv',variants)
        budgets = [(q,r) for q in CFG['q99_budgets'] for r in CFG['risk_budgets']]
        results = []
        for q, risk in [*budgets, (None,None)]:
            pool = (geometry if q is None else
                    geometry[(geometry.q99<=q+TOL)&(geometry.risk_5<=risk+TOL)])
            lookup = {(s,'pool'):v for s,v in records.items()}
            selected = propose(pool, lookup, full)
            chosen = geometry[geometry['mask']==selected].iloc[0]
            results.append(dict(q99_budget=q,risk_budget=risk,
                                feasible_reductions=len(pool)-1,chosen_mask=selected,
                                selected=chosen.selected,columns=chosen['columns'],q99=chosen.q99,risk_5=chosen.risk_5,
                                k=records[selected]['k'],coverage=records[selected]['coverage'],
                                singletons=records[selected]['singletons'],utility=records[selected]['utility']))
        write(directory/'relaxed_budget_choices.csv',results)


if __name__=='__main__':
    main()
