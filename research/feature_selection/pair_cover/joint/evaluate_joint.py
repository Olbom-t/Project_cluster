from pathlib import Path
import sys
import pandas as pd
import numpy as np
from optimize import fit
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pilot_cover import load,old,quality,group_risks,margins

def main():
    keys,x,names,*_=load(7)
    F=old.exact_matrix(x,old.atom(x.shape[1]))
    y,trace=fit(F)
    groups=group_risks(F,y)
    gap=margins(F,y)
    for g,ix in enumerate([np.flatnonzero(y==k) for k in range(len(groups))]):
        a,b=np.triu_indices(len(ix),1)
        groups.loc[g,'q95']=np.quantile(F[ix[a],ix[b]],.95)
        groups.loc[g,'median_margin']=np.median(gap[ix])
    good=groups.R<=.05
    covered=groups.loc[good,'n'].sum()
    assert covered==trace[-1]['covered'] and np.all(np.diff([r['covered'] for r in trace])>=0)
    res=dict(arm='joint',k=len(groups),final_empirical=covered/len(y),worst_R=groups.R.max(),median_margin=np.median(gap),**quality(F,y))
    previous=pd.read_csv(HERE.parent/'empirical/results.csv').query("arm=='empirical'")
    table=pd.concat([previous,pd.DataFrame([res])],ignore_index=True)
    table=table[['arm','k','final_empirical','c10','q','worst','worst_R','sil','median_margin','unjustified']]
    t=pd.DataFrame(trace)
    assigns=keys[['source_line','uik']].assign(group=y+1,margin=gap)
    for label,frame in [('comparison',table),('groups',groups),('steps',t)]:
        frame.to_csv(HERE/(label+'.csv'),index=False)
    with pd.ExcelWriter(HERE/'Joint_cover_ID7.xlsx') as w:
        for name,f in [('Сравнение',table),('Группы',groups),('Проходы',t),('Назначения',assigns)]:
            f.to_excel(w,sheet_name=name,index=False,freeze_panes=(1,2))
    print(table.round(5).to_string(index=False),t.to_string(index=False),sep='\n')
    print(groups.groupby(good).n.agg(['size','sum','min','max']))
if __name__=='__main__':main()
