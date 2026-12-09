from pathlib import Path
import pandas as pd
from openpyxl.utils import get_column_letter
P=Path(__file__).resolve().parent
def run():
    data=pd.read_csv(P/'comparison.csv')
    s=data.query("model=='native'").set_index('arm')[['k','q','c10','empirical','worst','worst_R','sil','median_margin','unjustified']]
    for model in ['hyper','multi']:
        for c in ['ari','J','weak']:
            s[c+'_'+model]=data.query('model==@model').groupby('arm')[c].mean()
    s.to_csv(P/'summary.csv',na_rep='NA')
    groups=pd.read_csv(P/'groups.csv');a=pd.read_csv(P/'assignments.csv')
    assert a.source_line.is_unique and a.group.notna().all() and len(a)==groups.n.sum()==4103
    with pd.ExcelWriter(P/'Pair_cover_ID7.xlsx',engine='openpyxl') as w:
        for name,f in [('Сравнение',s.reset_index()),('Измерения',data),('Первый центр',pd.read_csv(P/'prefix_diagnostic.csv')),('Группы',groups),('Профили',pd.read_csv(P/'profiles.csv')),('Назначения',a)]:
            f.to_excel(w,sheet_name=name,index=False,na_rep='NA')
            sh=w.sheets[name];sh.freeze_panes='C2';sh.auto_filter.ref=sh.dimensions
            for j,c in enumerate(f,1):sh.column_dimensions[get_column_letter(j)].width=max(13,min(42,max(len(c),f[c].astype(str).str.len().max())+2))
if __name__=='__main__':run()
