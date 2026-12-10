from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
def run():
    n,b,p,a=[pd.read_csv(P/(f+'.csv')) for f in ['native','replays','profiles','assignments']]
    assert len(a)==20953 and not a.duplicated(['id','source_line']).any()
    assert len(b)==80 and b.groupby(['id','model']).size().eq(4).all()
    assert (n.within>=.9).all() and (b.within>=.9).all()
    for i,grp in a.groupby('id'):
        s=n[n.id==i].iloc[0]
        assert len(grp)==s.n and grp.group.nunique()==s.k and np.isclose(grp.reliable_assignment.mean(),s.reliable)
        if s.r==.05: assert grp.error.max()<=.10
    avg=b.drop(columns=['rep','seed']).groupby(['id','model']).mean(numeric_only=True).reset_index()
    avg.to_csv(P/'replay_summary.csv',index=False)
    with pd.ExcelWriter(P/'Practical_profiles.xlsx',engine='xlsxwriter') as w:
        for name,df in [('Режимы',n),('Устойчивость',avg),('80 повторов',b),('Характерные профили',p),('Все УИК',a)]:
            df.to_excel(w,sheet_name=name,index=False,na_rep='NA',freeze_panes=(1,2))
            sh=w.sheets[name];sh.autofilter(0,0,len(df),len(df.columns)-1)
            for j,c in enumerate(df):sh.set_column(j,j,55 if c=='feature' else max(13,len(c)+2))
    print(n[['id','k','min_size','max_size','within','tail_median','max_error','q','worst','c10','sil','margin50','allpass','reliable']].round(3).to_string(index=False))
    print(avg[['id','model','k','ari','J','exact_profile','near_profile','error_change95']].round(3).to_string(index=False))
    for i in [5,7,19]:
        z=p[p.id==i];gs=z.drop_duplicates('group').nlargest(2,'n').group
        print(i,[(len(g),g.iloc[0].n,[(r.feature[:45],round(r.share,3)) for r in g.nlargest(3,'share').itertuples()]) for _,g in z[z.group.isin(gs)].groupby('group')])
if __name__=='__main__':run()
