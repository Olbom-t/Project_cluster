from pathlib import Path
import sys
import math
import numpy as np
import pandas as pd
from numba import njit
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cover import fit
from pilot_cover import load,old,quality,group_risks,margins,compact_geometry

@njit(cache=True)
def probabilities(x,F):
    n=x.sum(1)
    count,d=x.shape
    out=np.zeros_like(F,dtype=np.float64)
    for i in range(count):
        for j in range(i):
            pi=pj=0.
            for l in range(d):
                sign=x[i,l]*n[j]-x[j,l]*n[i]
                w=1. if sign>0 else (.5 if sign==0 else 0.)
                pi+=w*(x[i,l]+.5)
                pj+=w*(x[j,l]+.5)
            u=pi/(n[i]+d*.5);v=pj/(n[j]+d*.5)
            # At exact ties use a half-weight coordinate in the TV subgradient.
            vi=u*(1-u);vj=v*(1-v)
            for l in range(d):
                if x[i,l]*n[j]==x[j,l]*n[i]:
                    vi-=.25*(x[i,l]+.5)/(n[i]+d*.5)
                    vj-=.25*(x[j,l]+.5)/(n[j]+d*.5)
            sd=math.sqrt(max(0.,vi/n[i]+vj/n[j]))
            out[i,j]=out[j,i]=.5*math.erfc((.10-F[i,j])/(math.sqrt(2)*sd)) if sd else (1. if F[i,j]>.1 else 0.)
    return out

def main():
    keys,x,names,*_=load(7)
    F=old.exact_matrix(x,old.atom(x.shape[1]))
    rows=[];tabs=[]
    assignments=keys[['source_line','uik']].copy()
    for arm in ['empirical','probability']:
        if arm=='probability' and rows[0]['core_empirical']<.05:break
        B=F>.10 if arm=='empirical' else probabilities(x,F)
        y,info=fit(x,F,pair_scores=B,diagnostics=True)
        assert np.all(y>=0)
        assignments[arm]=y+1
        g=group_risks(F,y);k=len(g)
        cores=info.get('initial_groups',[])
        for j,row in g.iterrows():
            ix=cores[j] if cores else np.array([],int)
            n=len(ix)
            g.loc[j,'core_n']=n
            if n:
                a,b=np.triu_indices(n,1)
                g.loc[j,'core_R']=(F[ix[a],ix[b]]>.10).mean()
                g.loc[j,'core_score']=B[ix[a],ix[b]].mean()
        geom=quality(F,y) if k>1 else dict(**compact_geometry(F,y),sil=np.nan,unjustified=np.nan)
        gap=margins(F,y) if k>1 else np.full(len(x),np.nan)
        rows.append(dict(arm=arm,k=k,remaining=info['remainder'],initial=sum(info['core_sizes'])/len(x),
                    core_empirical=g.loc[g.get('core_R',pd.Series(np.nan,index=g.index))<=.05,'core_n'].sum()/len(x),
                    final_empirical=g.loc[g.R<=.05,'n'].sum()/len(x),worst_R=g.R.max(),
                    median_margin=np.median(gap),**geom))
        if cores and info['remainder']>=21 and k<64:
            free=np.setdiff1d(np.arange(len(x)),np.concatenate(cores))
            seed=info['stop_seed'];z=np.sqrt((x+.5)/(x.sum(1,keepdims=True)+x.shape[1]/2))
            ix=free[np.argsort(((z[free]-z[seed])**2).sum(1),kind='stable')]
            sums=np.array([B[i,ix[:j]].sum() for j,i in enumerate(ix)]).cumsum()
            ns=np.arange(21,len(ix)+1)
            rows[-1]['min_next_prefix_score']=(2*sums[20:]/(ns*(ns-1))).min()
        tabs.append(g.assign(arm=arm))
    res=pd.DataFrame(rows);groups=pd.concat(tabs)
    res.to_csv(HERE/'results.csv',index=False,na_rep='NA')
    groups.to_csv(HERE/'groups.csv',index=False,na_rep='NA')
    with pd.ExcelWriter(HERE/'Empirical_ID7.xlsx') as w:
        for name,f in [('Сравнение',res),('Группы',groups),('Назначения',assignments)]:
            f.to_excel(w,sheet_name=name,index=False,na_rep='NA',freeze_panes=(1,2))
    print(res.round(5).to_string(index=False))
if __name__=='__main__':main()
