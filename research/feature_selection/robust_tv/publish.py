from pathlib import Path
import pandas as pd
from openpyxl.utils import get_column_letter
HERE=Path(__file__).resolve().parent
def publish():
    result=pd.read_csv(HERE/'comparison.csv')
    assert result.groupby('arm').size().eq(9).all()
    native=result.query("model=='native'").set_index('arm')
    summary=native[['k','q','c10','worst','sil','median_margin','unjustified']].copy()
    for model in ['hyper','multi']:
        rounds=result[result.model==model].groupby('arm')
        for metric in ['q','c10','worst','sil','median_margin','ari','J','weak']:
            summary[metric+'_'+model]=rounds[metric].mean()
        summary['k_'+model]=rounds.k.agg(lambda v: '/'.join(map(str,v)))
    summary.to_csv(HERE/'summary.csv')
    tables={key:pd.read_csv(HERE/(key+'.csv')) for key in ['assignments','groups','profiles']}
    assert len(tables['assignments'])==4103 and tables['assignments'].source_line.is_unique
    assert tables['groups'].n.sum()==4103
    with pd.ExcelWriter(HERE/'TV_tree_ID7.xlsx',engine='openpyxl') as w:
        for name,f in [('Сравнение',summary.reset_index()),('Повторы',result),('Группы',tables['groups']),('Профили',tables['profiles']),('Назначения',tables['assignments'])]:
            f.to_excel(w,sheet_name=name,index=False,na_rep='NA')
            sh=w.sheets[name];sh.freeze_panes='C2';sh.auto_filter.ref=sh.dimensions
            for j,c in enumerate(f,1):sh.column_dimensions[get_column_letter(j)].width=max(13,min(42,max(len(c),f[c].astype(str).str.len().max())+2))
    print(summary.round(3).to_string())
if __name__=='__main__':publish()
