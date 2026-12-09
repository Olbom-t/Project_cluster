from pathlib import Path
import pandas as pd
from openpyxl.utils import get_column_letter
HERE=Path(__file__).resolve().parent
def publish():
    df=pd.read_csv(HERE/'comparison.csv')
    keys=['id','arm']
    s=df[df.model=='native'].set_index(keys)[['k','q','c10','worst','sil','median_margin','unjustified']].copy()
    for model in ['hyper','multi']:
        rounds=df[df.model==model].groupby(keys)
        for c in ['q','c10','worst','sil','median_margin','unjustified','ari','J','weak']:
            s[c+'_'+model]=rounds[c].mean()
        s['k_'+model]=rounds.k.agg(lambda v:'/'.join(map(str,v)))
    s.to_csv(HERE/'summary.csv',na_rep='NA')
    profiles=[];assignments=[]
    for i,n in [(5,3643),(7,4103),(19,1408)]:
        a=pd.read_csv(HERE/str(i)/'assignments.csv')
        p=pd.read_csv(HERE/str(i)/'profiles.csv')
        assert len(a)==n and a.source_line.is_unique and p.n.sum()==n and a.group.nunique()==len(p)
        p=p.merge(pd.read_csv(HERE/str(i)/'group_quality.csv'),on=['group','n'],validate='one_to_one')
        profiles.append(p.melt(id_vars=['group','n','q95'],var_name='feature',value_name='mean').assign(id=i))
        assignments.append(a.assign(id=i))
    with pd.ExcelWriter(HERE/'Residual_tree.xlsx',engine='openpyxl') as w:
        for name,f in [('Сравнение',s.reset_index()),('Повторы',df),('Причины остановки',pd.read_csv(HERE/'decomposition.csv')),('Профили',pd.concat(profiles)),('Назначения',pd.concat(assignments))]:
            f.to_excel(w,sheet_name=name,index=False,na_rep='NA')
            sh=w.sheets[name];sh.freeze_panes='C2';sh.auto_filter.ref=sh.dimensions
            for j,c in enumerate(f,1):sh.column_dimensions[get_column_letter(j)].width=max(13,min(42,max(len(c),f[c].astype(str).str.len().max())+2))
    print(s[['k','q','worst','c10','sil','median_margin','ari_hyper','ari_multi','J_hyper','J_multi','k_hyper','k_multi']].round(4).to_string())
if __name__=='__main__':publish()
