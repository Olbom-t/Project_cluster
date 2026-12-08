"""Publish the paired comparisons and all membership vectors."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent


def publish(stage):
    paths = sorted((HERE/stage).glob('[0-9]*'),key=lambda p:int(p.name))
    def table(name):
        return pd.concat([pd.read_csv(p/(name+'.csv')) for p in paths],ignore_index=True)
    outer=table('outer')
    summary=table('native').drop(columns=['rep','seed','model']).set_index(['id','arm'])
    fields=['k','ari','J','weak']
    for name,r in outer.groupby('model'):
        summary=summary.join(r.groupby(['id','arm'])[fields].mean().add_prefix(name+'_'))
    summary=summary.reset_index()
    summary.to_csv(HERE/stage/'summary.csv',index=False)
    tables={'Сравнение':summary,'Условия допуска':pd.read_csv(HERE/stage/'gates.csv'),
            'Группы':table('groups'),'Профили голосования':table('profiles'),'Принадлежности УИК':table('memberships'),
            'Назначения и надёжность':table('assignments'),'Повторы H и M':outer,'Выбор числа групп':table('scales')}
    with pd.ExcelWriter(HERE/f'Soft_TV_{stage}.xlsx',engine='xlsxwriter') as w:
        for title,df in tables.items():
            df=df[['id',*[col for col in df if col!='id']]]
            df.to_excel(w,sheet_name=title,index=False)
            sh=w.sheets[title]
            sh.freeze_panes(1,2)
            sh.autofilter(0,0,len(df),len(df.columns)-1)
            for i,col in enumerate(df):
                sh.set_column(i,i,55 if col in ['feature','contrast','model_failures'] else max(12,len(col)+1))


if __name__=='__main__':
    for stage in ['pilot','confirmation']:
        if (HERE/stage/'gates.csv').exists():
            publish(stage)
