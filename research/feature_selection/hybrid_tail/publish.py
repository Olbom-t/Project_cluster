from pathlib import Path
import pandas as pd
from openpyxl.utils import get_column_letter
HERE=Path(__file__).resolve().parent

def main():
    df=pd.read_csv(HERE/'comparison.csv')
    audit=pd.read_csv(HERE/'audit.csv')
    assert df.groupby('arm').size().eq(9).all()
    equal=df[df.arm.str.endswith('_equal')].groupby(['model','rep'])
    assert equal.k.nunique().eq(1).all()
    summ=df[df.model=='native'].set_index('arm')[['k','q','c10','worst','sil','unjustified','median_margin']].copy()
    for model in ['hyper','multi']:
        rounds=df[df.model==model].groupby('arm')
        for field in ['q','c10','worst','sil','ari','J','weak','median_margin','unjustified']:
            summ[field+'_'+model]=rounds[field].mean()
        summ['k_'+model]=rounds.k.agg(lambda v:'/'.join(map(str,v)))
    summ.to_csv(HERE/'summary.csv')
    tables={key:pd.read_csv(HERE/(key+'.csv')) for key in ['assignments','groups','profiles']}
    a=tables['assignments']
    assert len(a)==4103 and a.source_line.is_unique and a.group.notna().all()
    assert len(tables['profiles'])==14*summ.loc['hybrid','k']
    with pd.ExcelWriter(HERE/'Hybrid_ID7.xlsx',engine='openpyxl') as w:
        for name,f in [('Сравнение',summ.reset_index()),('Парные измерения',df),('Локальные разрезы',audit),('Группы',tables['groups']),('Профили',tables['profiles']),('Назначения',a)]:
            f.to_excel(w,sheet_name=name,index=False,na_rep='NA')
            sh=w.sheets[name];sh.freeze_panes='C2';sh.auto_filter.ref=sh.dimensions
            for j,c in enumerate(f,1):
                sh.column_dimensions[get_column_letter(j)].width=max(13,min(42,max(len(c),f[c].astype(str).str.len().max())+2))
    print(summ.round(4).to_string())
    print(audit.groupby(['model','decision']).size())
if __name__=='__main__':main()
