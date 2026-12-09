from pathlib import Path
import pandas as pd
from openpyxl.utils import get_column_letter
HERE=Path(__file__).resolve().parent
def publish():
    records=[];profiles=[];assignments=[];groups=[]
    for i in [5,7,19]:
        base=HERE.parent/'robust_code/7' if i==7 else HERE/str(i)
        records.append(pd.read_csv(base/'comparison.csv').assign(id=i))
        for arm,path,pre in [('core',base,''),('shift',HERE/str(i),'shift_')]:
            if arm=='shift' and not (path/'shift.csv').exists():continue
            if arm=='shift':records.append(pd.read_csv(path/'shift.csv').assign(id=i))
            p=pd.read_csv(path/(pre+'profiles.csv')).assign(id=i,arm=arm)
            if 'group' not in p:p['group']=1
            profiles.append(p)
            a=pd.read_csv(path/(pre+'assignments.csv')).assign(id=i,arm=arm)
            assignments.append(a)
            if (path/(pre+'groups.csv')).exists():g=pd.read_csv(path/(pre+'groups.csv'))
            else:g=pd.DataFrame([dict(group=1,n=len(a))])
            groups.append(g.assign(id=i,arm=arm))
    d=pd.concat(records,ignore_index=True)
    keys=['id','arm']
    s=d.query("model=='native'").set_index(keys)[['k','q','c10','worst','sil','median_margin','unjustified']].copy()
    for model in ['hyper','multi']:
        rounds=d[d.model==model].groupby(keys)
        for col in ['q','c10','worst','sil','median_margin','unjustified','ari','J','weak']:
            s[col+'_'+model]=rounds[col].mean()
        s['k_'+model]=rounds.k.agg(lambda v:'/'.join(map(str,v)))
    assert d.groupby(keys).size().eq(9).all()
    counts={5:3643,7:4103,19:1408}
    for a in assignments:assert a.source_line.is_unique and len(a)==counts[a.id.iloc[0]]
    s.to_csv(HERE/'summary.csv',na_rep='NA')
    with pd.ExcelWriter(HERE/'Hellinger_transfer.xlsx',engine='openpyxl') as w:
        for name,f in [('Сравнение',s.reset_index()),('Парные измерения',d),('Профили',pd.concat(profiles)),('Группы',pd.concat(groups)),('Назначения',pd.concat(assignments)),('Корректировка ID7',pd.read_csv(HERE/'7/edges.csv'))]:
            f.to_excel(w,sheet_name=name,index=False,na_rep='NA')
            sh=w.sheets[name];sh.freeze_panes='C2';sh.auto_filter.ref=sh.dimensions
            for j,c in enumerate(f,1):sh.column_dimensions[get_column_letter(j)].width=max(13,min(42,max(len(c),f[c].astype(str).str.len().max())+2))
if __name__=='__main__':publish()
