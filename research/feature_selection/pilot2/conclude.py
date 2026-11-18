"""Conservative selection, parameter sensitivity and Pareto summaries."""
from shared import *
from trees import passes_primary


def nondominated(frame,minimize,maximize):
    values=np.column_stack([frame[minimize].to_numpy(),-frame[maximize].to_numpy()])
    return [not np.any(np.all(values<=row+TOL,axis=1)&np.any(values<row-TOL,axis=1)) for row in values]


def main():
    for key in FILES:
        out=HERE/'results'/key
        geo=pd.read_csv(out/'geometry.csv'); p=pd.read_csv(out/'partitions.csv')
        st=pd.read_csv(out/'stability_repeats.csv')
        component_count=len(json.loads((PILOT/'results'/key/'components.json').read_text()))
        full=2**component_count-1
        candidate=int(json.loads((out/'trees.json').read_text())['initial_proposal'])
        repeats=st[(st.ballot_fraction==.8)&(st['mode']=='auto')]
        multi=repeats[repeats.name=='multi']
        match=int((multi.draw_mask==candidate).sum())
        ari=multi.ari.mean(); ref=repeats[repeats.name=='full'].ari.mean()
        keep=match*2>len(multi) and ari+TOL>=ref
        final=candidate if keep else full
        (out/'decision.json').write_text(json.dumps(dict(initial=candidate,final=final,full=full,
              same_mask=match,repeats=len(multi),mean_ari_reselection=ari,mean_ari_full=ref,
              policy='absolute majority and ARI >= full on the eight matched 80-percent replicates',
              nontrivial_reduction=bool(final!=full)),indent=2))
        g=geo.copy()
        g['pareto_geometry']=nondominated(g,['dimension','mean','q95','q99','maximum','risk_5'],['local10'])
        write(out/'geometry_front.csv',g)
        cond=repeats[repeats.name=='conditional_mask'].groupby(['base_mask','representation']).ari.mean().rename('ARI_cond').reset_index()
        a=p[p['mode']=='auto'].merge(g,left_on=['mask','representation'],right_on=['mask','repr'],
                                   suffixes=('','_geometry')).merge(cond,left_on=['mask','representation'],right_on=['base_mask','representation'])
        a['pareto_partition']=nondominated(a,['dimension','k','singletons','risk_5','q99'],['coverage','utility','ARI_cond'])
        write(out/'partition_front.csv',a)
        constraints=[]
        for e in CFG['q99_budgets']:
            for risk in CFG['risk_budgets']:
                pool=g[(g['repr']=='pool')&(g.q99<=e+TOL)&(g.risk_5<=risk+TOL)]
                reduced=pool[pool['mask']!=full]
                constraints.append(dict(max_q99=e,max_risk=risk,feasible_reductions=len(reduced),
                                  min_columns=pool['columns'].min(),min_effective_dimension=pool.dimension.min()))
        write(out/'budget_sensitivity.csv',constraints)
        clusters=pd.read_csv(out/'clusters.csv').merge(pd.read_csv(out/'cluster_stability.csv').query("name=='conditional_mask'")
                           [['mask','representation','mode','cluster','mean_best_J']],
                           on=['mask','representation','mode','cluster'],validate='one_to_one')
        assert len(clusters)==len(pd.read_csv(out/'clusters.csv',usecols=['mask']))
        write(out/'cluster_quality_and_stability.csv.gz',clusters)


if __name__=='__main__':main()
