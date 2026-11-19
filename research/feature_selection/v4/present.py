from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pilot import INDEX,OLD
from method import ROOT


def md(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',
        *['| '+' | '.join(map(str,row))+' |' for row in rows]])+'\n'


def num(v,scale=1):
    return '—' if pd.isna(v) else f'{v*scale:.3f}'.rstrip('0').rstrip('.').replace('.',',')


def pct(v):return num(v,100)


def main():
    z=pd.read_csv(ROOT/'summary.csv',dtype={'id':str});docs=['# Результаты версии 4.0','',
        'F и худшая F — проценты близких пар в полном профиле. Вне групп все УИК доступны по исходным номерам. Отсутствующие назначения в Excel и CSV означают «не подтверждено».','']
    docs.append(md(['Массив','Столбцов до / после','k','Размеры мин / мед / макс','Крупнейшая, %','Вне групп','Покрытие, %','F / худшая F, %','ARI фикс. / полный повтор','Сек.'],[
        (r.region+', '+r.election,f'{r.d} / {r.columns}',r.k,
        (' / '.join(num(h([int(v) for v in r.sizes.split()])) for h in (min,np.median,max)) if r.k else '—'),
        pct(r.largest_fraction),r.unassigned,pct(r.coverage),pct(r.F)+' / '+pct(r.worst),
        num(r.ari)+' / '+num(r.ari_complete),num(r.seconds)) for r in z.itertuples()]))
    docs+=['## Проверка сокращения','']
    docs.append(md(['Массив','Итоговый остаток, номера','Q99 / максимум потери, п. п.','Ложные, %','Соседи, %','Полный профиль: охват / F, % / ARI','Повтор исходной маски, из 12','F на изменённых / исходных голосах, %'],
        [(r.region+', '+r.election,' '.join(str(j+1) for j in range(r.d) if not r.mask&(1<<j)) or '—',
          pct(r.q99)+' / '+pct(r.maximum),pct(r.risk),pct(r.local),pct(r.full_coverage)+' / '+pct(r.full_F)+' / '+num(r.ari_full),
          round(r.composition_repeat*12),pct(r.complete_F_perturbed)+' / '+pct(r.complete_F_original)) for r in z.itertuples()]))
    docs+=['## Достижимость при доле близких пар 90%, TV≤5 п. п. и поддержке не менее пяти УИК','']
    docs.append(md(['Массив','Общая верхняя граница, %','Верхняя граница при k≤30, %','Точный максимум на дереве, %','Найдено графом, %','Охват групп со средним Жаккаром ≥0,5, %','Статус для цели 80%'],[
        (r.region+', '+r.election,pct(r.upper_min5),pct(r.upper_cap30),pct(r.tree_optimum),pct(r.coverage),pct(r.stable_coverage),r.status80) for r in z.itertuples()]))
    (ROOT/'RESULTS.md').write_text('\n'.join(docs))
    pilots=[];levels=[];scales=[];abl=[];controls=[];pilotgroups=[];pdox=['# Три массива разработки механизма','']
    for key in ['01','11','12']:
        old=json.loads((ROOT/'pilot'/key/'legacy.json').read_text());folder=ROOT/'pilot'/key
        selected=pd.read_csv(folder/'selected_approaches.csv')
        oldgr=pd.read_csv(OLD/key/'groups.csv').query("profile=='final'")
        av=dict(algorithm='3.1',mask=old['mask'],k=old['k'],coverage=old['coverage'],F=old['F'],worst=old['worst'],
            largest=old['largest'],largest_fraction=old['largest']/INDEX.iloc[int(key)-1].kept,
            bad=old['heterogeneous_n'],singletons=old['singles'],ari=old['ari'],seconds=old['seconds'],
            median_size=oldgr.n.median(),unassigned=0)
        selected=pd.concat([pd.DataFrame([av]),selected],ignore_index=True)
        pilots.append(selected.assign(id=key));levels.append(pd.read_csv(folder/'approaches.csv').assign(id=key))
        scales.append(pd.read_csv(folder/'thresholds.csv').assign(id=key));abl.append(pd.read_csv(folder/'local_at_five.csv').assign(id=key))
        controls.append(pd.read_csv(folder/'objective_control.csv').assign(id=key));pilotgroups.append(pd.read_csv(folder/'selected_groups.csv').assign(id=key))
        ent=INDEX.iloc[int(key)-1];pdox+=['## '+ent.region+', '+ent.election,'']
        pdox.append(md(['Модель','Номера долей вне остатка','k','Медиана / макс. размера','Крупнейшая, %','Одиночек / вне групп','Покрытие, %','F / худшая F, %','УИК в неоднородных группах','ARI','Секунды'],[
            (r.algorithm,' '.join(str(j+1) for j in range(14 if ent.election=='дума' else 4) if int(r.mask)&1<<j),r.k,num(r.median_size)+' / '+str(r.largest),
             pct(r.largest_fraction),f'{r.singletons} / {r.unassigned}',pct(r.coverage),pct(r.F)+' / '+pct(r.worst),r.bad,num(r.ari),num(r.seconds)) for r in selected.itertuples()]))
    pdox+=['Время 3.1 включает её полный протокол с 80 повторами. Для новых пилотных вариантов здесь показаны время выбора и восемь повторов при фиксированной маске. Сопоставимое время построения самого разбиения на одном полном профиле записано в approaches.csv. Подробные размеры и индивидуальные оценки групп находятся в книге.','']
    (ROOT/'PILOT.md').write_text('\n'.join(pdox))
    def combined(file):
        return pd.concat([pd.read_csv(ROOT/'results'/k/file).assign(id=k) for k in z.id],ignore_index=True)
    notes=pd.DataFrame({'Поле':['coverage','unassigned','F / worst','pair_q95','ari / ari_complete','J_mean / J_complete','tau / q99','upper_min5 / tree_optimum','id'],
        'Значение':['Доля всех УИК в опубликованных группах','Количество УИК без подтверждённой группы','Доля близких пар среди всех внутригрупповых пар / в худшей группе',
        '95-й процентиль полного TV всех принятых пар','Средний ARI 80 фиксированных / 12 полностью вложенных повторов','Лучший Жаккар группы в фиксированных / полностью вложенных повторах',
        'Расстояния и потери в CSV и книге даны в долях единицы, умножьте на 100 для п. п.','Верхняя граница для всех разбиений / точная максимальная доля на конкретном дереве','Номер строки в inventory.csv с единицы']})
    names=[]
    for k in z.id:
        s=json.loads((ROOT/'results'/k/'summary.json').read_text())
        for j in range(s['d']):
            kept=bool(s['mask']&1<<j)
            idx=sum(bool(s['mask']&1<<h)==kept for h in range(j))
            names.append(dict(id=k,number=j+1,name=s['kept' if kept else 'pooled'][idx],kept=kept))
    tabs={'Справка':notes,'12 массивов':z,'Участники':pd.DataFrame(names),'Три пилота':pd.concat(pilots),
        'Пилотные группы':pd.concat(pilotgroups),'Причины остатка':pd.concat(controls),'Пилотная детализация':pd.concat(levels),
        'Пороги сходства':pd.concat(scales),'Соседство и качество':pd.concat(abl),'Финальные группы':pd.read_csv(ROOT/'all_groups.csv'),
        'Все назначения':combined('assignments.csv'),'Детализация':pd.read_csv(ROOT/'detail_levels.csv'),
        'Достижимость':pd.read_csv(ROOT/'feasibility.csv'),'Представители групп':pd.read_csv(ROOT/'representatives.csv'),'Чувствительность проверки':pd.read_csv(ROOT/'guard_comparison.csv'),'Парные повторы':combined('repeats.csv'),'Полные повторы':combined('complete_repeats.csv')}
    with pd.ExcelWriter(ROOT/'TABLES.xlsx',engine='xlsxwriter') as x:
        for tab,frame in tabs.items():
            frame.to_excel(x,index=False,sheet_name=tab);ws=x.sheets[tab];ws.freeze_panes(1,1)
            ws.autofilter(0,0,len(frame),len(frame.columns)-1)
            for j,col in enumerate(frame):ws.set_column(j,j,74 if col=='Значение' else 35 if col in ('region','name','status80') else max(12,min(28,len(col)+2)))
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained',sharey=True)
    for ax,df in zip(axes,levels):
        df=df[df['mask']==df['mask'].max()]
        for alg,col in [('tree','#986039'),('graph','#205f76')]:
            f=df[df.algorithm==alg]
            ax.plot(f.m,f.coverage*100,'o-',color=col,label=('Дерево' if alg=='tree' else 'Граф'))
        key=df.id.iloc[0];r=INDEX.iloc[int(key)-1];ax.set_title(r.region+'\n'+r.election);ax.set_xlabel('Минимальный размер группы');ax.grid(alpha=.2)
    axes[0].set_ylabel('Охват, %');axes[0].legend();fig.savefig(ROOT/'support.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
