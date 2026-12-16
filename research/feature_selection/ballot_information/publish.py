from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
def run():
    base=pd.read_csv(P/'reference.csv');tr=pd.read_csv(P/'comparisons.csv')
    features=pd.read_csv(P/'information.csv');re=pd.read_csv(P/'replays.csv')
    old=pd.read_csv(P.parent/'dimensional_selection/tables/candidates.csv')
    res=[]
    for row in tr.itertuples():
        f=base[base.id==row.id].iloc[0]
        d=len(features[features.id==row.id])-len(row.block.split())
        for method in ['mass','variance']:
            o=old[(old.id==row.id)&(old.dim==d)&old.methods.str.split('|',regex=False).apply(lambda x:method in x)]
            if o.empty:continue
            v=o.iloc[0];assert v.k==f.k and v.alg==f.alg
            res.append(dict(id=row.id,block=row.block,dimension=d,rule=method,archive_mask=v['mask'],
                candidate_q=row.q,archive_q=v.q,candidate_c10=row.c10,archive_c10=v.c10,
                candidate_sil=row.sil,archive_sil=v.sil))
    comp=pd.DataFrame(res);comp.to_csv(P/'archived_rules.csv',index=False)
    assert base.n.sum()==20953 and len(features)==90 and len(re)==16 and base.accepted.isna().all()
    with pd.ExcelWriter(P/'Ballot_information.xlsx',engine='xlsxwriter') as w:
        for name,df in [('Решения',base),('Исходные признаки',features),('Новые составы',tr),('Парные повторы',re),('Простые правила',comp)]:
            df.to_excel(w,sheet_name=name,index=False,na_rep='NA',freeze_panes=(1,1))
            s=w.sheets[name];s.autofilter(0,0,len(df),len(df.columns)-1);s.set_column(0,len(df.columns)-1,17)
            if 'feature' in df:s.set_column(df.columns.get_loc('feature'),df.columns.get_loc('feature'),65)
if __name__=='__main__':run()
