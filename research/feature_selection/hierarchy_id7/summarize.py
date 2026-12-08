"""Publish native results and paired replay summaries without fitting partitions."""
from pathlib import Path
import pandas as pd
import numpy as np
from openpyxl.utils import get_column_letter

root = Path(__file__).resolve().parent
metrics = pd.read_csv(root/'levels.csv')
native = metrics.query("model=='native'").set_index('arm')
summary = native[['k','q','c10','worst','sil','median_margin','unjustified']].copy()
for model in ['hyper','multi']:
    outer = metrics[metrics.model==model].groupby('arm')
    for col in ['ari','J','weak']:
        summary[col+'_'+model] = outer[col].mean()
    summary['k_range_'+model] = outer.k.agg(lambda v: f'{v.min()}–{v.max()}')
summary.to_csv(root/'comparison.csv')
groups = pd.read_csv(root/'groups.csv',dtype={'path':str})
a = pd.read_csv(root/'assignments.csv',dtype={'path':str})
p = pd.read_csv(root/'profiles.csv',dtype={'path':str})
a['reliable'] = (a.margin>0)&(a.J_H>=.5)&(a.J_M>=.5)
r = a.groupby(['arm','path'],as_index=False).reliable.mean()
groups=groups.merge(r,on=['arm','path'],validate='one_to_one')
tree=groups.drop_duplicates('path').sort_values('path')
profiles=p.pivot(index=['arm','path'],columns='feature',values='mean').reset_index()
tree=tree.merge(profiles,on=['arm','path'],validate='one_to_one')
with pd.ExcelWriter(root/'Hierarchy_ID7.xlsx',engine='openpyxl') as writer:
    for label,frame in [('Сравнение',summary.reset_index()),('Дерево и профили',tree),
                        ('Группы по уровням',groups),('Уровни и повторы',metrics),('Принадлежность УИК',a),
                        ('Профили и медоиды',p),('Проверки делений',pd.read_csv(root/'splits.csv',dtype={'path':str}))]:
        frame.to_excel(writer,sheet_name=label,index=False)
        sheet=writer.sheets[label]
        sheet.freeze_panes='C2'
        sheet.auto_filter.ref=sheet.dimensions
        for j,c in enumerate(frame,1):
            sheet.column_dimensions[get_column_letter(j)].width=min(45,max(13,len(c)+2))
print(summary.round(3).to_string())
print(tree[['path','n','q95','J_H','J_M','reliable']].round(3).to_string(index=False))
