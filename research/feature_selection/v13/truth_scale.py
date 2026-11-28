"""Isolate resolution from feature selection on the three fresh discrete generators."""
from prefix13 import sample
from study13 import R,decode,shares,project,tree,choose,ari,pd,np
rows=[]
for scenario in (0,1,4):
    for j in range(12):
        tag=f'S{scenario}_{j:02}'
        counts,theta,truth=sample(scenario,j)
        k_true=len(np.unique(truth))
        p=shares(counts)
        original=pd.read_csv(R/'prefix_result'/f'{tag}.csv').iloc[0]
        projected=project(p,decode(original.s))
        labs=tree(projected,sorted({k_true,int(original.k)}))
        rows.append(dict(scenario=scenario,rep=j,truth_k=k_true,selected_k=original.k,
                         ARI_frozen=ari(truth,labs[original.k]),ARI_oracle_k=ari(truth,labs[k_true])))
pd.DataFrame(rows).to_csv(R/'truth_scale.csv',index=False)
