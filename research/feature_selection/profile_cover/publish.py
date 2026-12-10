from pathlib import Path
import pandas as pd
import numpy as np
from openpyxl.utils import get_column_letter
P=Path(__file__).resolve().parent
def run():
    data={name:pd.read_csv(P/(name+'.csv')) for name in ['native','bounds','curves','replays','assignments','profiles']}
    a=data['assignments'];n=data['native']
    assert len(a)==20953 and not a.duplicated(['id','source_line']).any()
    assert a.error.max()<=.10+1e-12 and (n.lower<=n.k).all()
    assert len(data['bounds'])==120 and len(data['replays'])==24
    for i,sub in a.groupby('id'):
        counts=n[n.id==i].iloc[0]
        assert sub.group.nunique()==counts.k and np.isclose((sub.error<=.05).mean(),counts.within5)
    re=data['replays'].groupby(['id','model']).mean(numeric_only=True).reset_index()
    re.to_csv(P/'replay_summary.csv',index=False)
    with pd.ExcelWriter(P/'Representative_profiles.xlsx',engine='xlsxwriter') as w:
        for label,df in [('10 массивов',n),('Границы',data['bounds']),('Кривые покрытия',data['curves']),('Устойчивость',re),('Парные измерения',data['replays']),('Реестр УИК',a),('Центры',data['profiles'])]:
            df.to_excel(w,sheet_name=label,index=False,na_rep='NA',freeze_panes=(1,2))
            sh=w.sheets[label];sh.autofilter(0,0,len(df),len(df.columns)-1)
            for j,c in enumerate(df):sh.set_column(j,j,min(55,max(13,len(c)+2)))
    print(re[['id','model','k','ari','J','exact_profile','near_profile']].round(3).to_string(index=False))
if __name__=='__main__':run()
