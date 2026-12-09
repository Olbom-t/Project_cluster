"""Diagnose the registered first seed; no alternative seeds or fits."""
from pathlib import Path
import numpy as np
import pandas as pd
from pilot_cover import load,old,group_risks
from cover import risk_edges,TAU
P=Path(__file__).resolve().parent
def run():
    keys,x,names,*_=load(7)
    n=x.sum(1)
    F=old.exact_matrix(x,old.atom(x.shape[1]))
    z=np.sqrt((x+.5)/(n[:,None]+x.shape[1]/2))
    seed=np.argmax((F<=TAU/2).sum(1))
    order=np.argsort(np.sum((z-z[seed])**2,axis=1),kind='stable')
    B=risk_edges(x,n,F)
    A=F>TAU
    basin=np.flatnonzero(F[seed]<=TAU/2)
    print('radius',len(basin),'seed',keys.source_line.iloc[seed], 'B rate in basin',B[np.ix_(basin,basin)].sum()/(len(basin)*(len(basin)-1)))
    data=[];ac=bc=0
    for j,i in enumerate(order):
        ac+=A[i,order[:j]].sum();bc+=B[i,order[:j]].sum()
        if j>=20:
            num=j*(j+1)//2
            data.append(dict(size=j+1,empirical_R=ac/num,robust_R=bc/num))
    df=pd.DataFrame(data);df.to_csv(P/'prefix_diagnostic.csv',index=False)
    print(df.iloc[[0,df.robust_R.argmin()]],df[df.empirical_R<=.05].tail(1))
    print(pd.read_csv(P/'comparison.csv').query("model=='native'")[['arm','q','worst','empirical','c10','worst_R','min_size','largest']])
if __name__=='__main__':run()
