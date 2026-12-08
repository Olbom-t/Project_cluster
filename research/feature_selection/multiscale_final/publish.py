"""Publish paired comparisons and row-level results of the completed stages."""
from pathlib import Path
import json
import pandas as pd

HERE=Path(__file__).resolve().parent
def publish():
    decision=json.loads((HERE/'decision.json').read_text())
    for stage in (['pilot','confirmation'] if decision['confirmation'] else ['pilot']):
        folder=HERE/stage
        files=sorted(p for p in folder.iterdir() if p.is_dir())
        tables={name:pd.concat([pd.read_csv(p/(name+'.csv')) for p in files],ignore_index=True)
                for name in ['native','outer','scales','groups','profiles','assignments']}
        ix=['id','arm']
        summary=tables['native'].drop(columns=['rep','model','seed']).set_index(ix)
        for key,x in tables['outer'].groupby('model'):
            summary=summary.join(x.groupby(ix)[['k','ari','J','weak']].mean().add_prefix(key+'_'))
        summary=summary.join(tables['assignments'].groupby(ix).size().rename('n')).reset_index()
        summary.to_csv(folder/'summary.csv',index=False)
        titles={'summary':'Сравнение','gates':'Причины решения','scales':'Масштабы','outer':'Парные повторы',
                'groups':'Группы и ветви','assignments':'Назначения УИК','profiles':'Профили групп'}
        with pd.ExcelWriter(HERE/f'Multiscale_{stage}.xlsx',engine='xlsxwriter') as w:
            for name,df in {'summary':summary,'gates':pd.read_csv(folder/'gates.csv'),
                            **{k:tables[k] for k in titles if k in tables}}.items():
                title=titles[name]
                df.to_excel(w,sheet_name=title,index=False)
                sheet=w.sheets[title]
                sheet.freeze_panes(1,2)
                sheet.autofilter(0,0,len(df),len(df.columns)-1)
                for j,col in enumerate(df):
                    width = 59 if col in ['feature','contrast','model_failures'] else 26 if col=='native_failures' else max(13,len(col)+2)
                    sheet.set_column(j,j,width)
if __name__=='__main__':publish()
