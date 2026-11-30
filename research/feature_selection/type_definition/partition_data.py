from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
def partition():
    base=pd.read_csv(R.parent/'v12_feature_trials/BASELINE_20.csv')
    rows=[]
    for _,r in base.iterrows():
        i=int(r.ID)
        src=R.parent/('v12/results' if i<=12 else 'EV1_receipt2/runs')
        runs=pd.concat([pd.read_csv(f).query("mode=='joint'") for f in sorted((src/'outer').glob(f'{i:02}_*.csv'))])
        scores=runs.assign(same=runs.same_k & runs.same_alg).groupby('model').agg(ari=('ari','mean'),same=('same','mean'),n=('ari','size'))
        rows.append(dict(ID=i,name=r.массив,n=int(r.УИК),d=int(r.признаков),C=r.c10,Q=r.q,H=scores.loc['hyper','ari'],M=scores.loc['multi','ari'],repeat=scores.same.min(),R_H=scores.loc['hyper','n'],R_M=scores.loc['multi','n'],conflict=(r.c10>=.90)!=(scores.loc['hyper','ari']>=.5),full=r.Б_dim==r.размерность_исходная))
    data=pd.DataFrame(rows);data['stability']=data[['H','M']].min(axis=1)
    for d,g in data.groupby('d'):
        # A larger value means greater difficulty on each ordered axis.
        quality=list(zip(1-g.C,g.Q))
        vals=np.column_stack([[sorted(set(quality)).index(k) for k in quality],-g.stability,-g.repeat])
        left=list(range(len(g)));level=0
        while left:
            level+=1
            front=[i for i in left if not any(np.all(vals[j]>=vals[i]) and np.any(vals[j]>vals[i]) for j in left)]
            data.loc[g.index[front],'layer']=level
            left=[i for i in left if i not in front]
    data['rank']=data.sort_values(['layer','conflict','stability','repeat','Q','ID'],ascending=[True,False,True,True,False,True]).groupby('d').cumcount()+1
    data['development']=data['rank']<=5
    data.to_csv(R/'SPLIT.csv',index=False);return data
if __name__=='__main__':print(partition().query('development')[['ID','name','n']].to_string(index=False))
