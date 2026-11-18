"""Build the pair atlas, numerical tables and scientific figures from saved CSV."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from core import HERE,CFG

ROOT=HERE/'results'
NAMES={'altai':'Алтайский край · Дума','rostov':'Ростовская область · Президент'}
LABEL={'full':'Полный профиль','exact':'Отбор по потере TV','variance':'Дисперсия','laplacian':'Laplacian Score',
       'forward':'Прямой поиск','backward':'Обратный поиск'}
COLORS=['#205a83','#cc641c','#397758']


def table(header, rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])


def num(value,places=2):
    return f'{value:.{places}f}'.replace('.',',')


def atlas():
    doc=['# Реальные пары УИК','Пары выбраны только из обучающих ТИК. Для TV использованы ориентиры 0,001, 0,015, 0,04, 0,08 и 0,20. Отдельно показаны минимальный и максимальный H среди пар с TV от 0,049 до 0,051. Это целенаправленные иллюстрации шкалы и её расхождений. Их частота в атласе не характеризует частоту в массиве.']
    labels={'tv_near_0.001':'Ближайшая к 0,1 п. п.','tv_near_0.015':'Ближайшая к 1,5 п. п.',
            'tv_near_0.04':'Около 4 п. п.','tv_near_0.08':'Около 8 п. п.','tv_near_0.2':'Около 20 п. п.',
            'same_tv_small_H':'При TV около 5 п. п. · минимальный H',
            'same_tv_large_H':'При TV около 5 п. п. · максимальный H'}
    for key,title in NAMES.items():
        root=ROOT/key
        rows=pd.read_csv(root/'examples.csv')
        names=json.loads((root/'components.json').read_text())
        doc+=['## '+title,'Порядок компонентов соответствует графе «номер» в таблице ниже. Для каждого участка приведены целые голоса и доли от его числа действительных бюллетеней. Числа в процентах округлены только для чтения.',
              table(['Номер','Участник'],names.items())]
        for (_, _),grp in rows.groupby(['line_a','line_b'],sort=False):
            r=grp.iloc[0]
            doc+=['### '+' / '.join(labels[g] for g in grp.example)+f' — {r.uik_a} и {r.uik_b}',
                  table(['УИК и ТИК','Действительные','Голоса по участникам','Доли, %'],[
                     [r['uik_'+t]+' · '+r['tik_'+t],r['valid_'+t],
                      ' · '.join(map(str,json.loads(r['counts_'+t]))),
                      ' · '.join(num(x) for x in json.loads(r['percent_'+t]))] for t in ('a','b')])]
            p,q=[np.array(json.loads(r['counts_'+t]))/r['valid_'+t] for t in ('a','b')]
            j=np.argmax(abs(p-q)); h=np.argmax((np.sqrt(p)-np.sqrt(q))**2)
            yes=[str(int(100*t)) for t in CFG['tv_scenarios'] if r.TV<=t+1e-12]
            doc.append(f'TV = {num(100*r.TV,3)} п. п., H = {num(r.H,4)}, √JS₂ = {num(r.JSroot,4)}. '
                       f'Наибольшая разность долей у участника № {j+1} ({num(100*p[j])}% и {num(100*q[j])}%). '
                       f'Наибольший вклад в квадрат H у участника № {h+1}. '
                       +'Из порогов 2, 5 и 10 п. п. пройдены '+(', '.join(yes)+' п. п.' if yes else '0 из 3.')+
                       f' Положение пары по рангу снизу среди обучающих пар составляет {num(r.percentile_TV,3)}% для TV и {num(r.percentile_H,3)}% для H.')
    (HERE/'PAIRS.md').write_text('\n\n'.join(doc)+'\n')


def charts():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'figure.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(11.2,7.5),layout='constrained')
    fig2,other=plt.subplots(1,2,figsize=(10.8,4),layout='constrained')
    for col,(key,title) in enumerate(NAMES.items()):
        root=ROOT/key
        data=pd.read_csv(root/'distance_cdf.csv')
        ax=axes[0,col]
        for metric,color in zip(['TV','H','JSroot'],COLORS):
            s=data[data.metric==metric]
            ax.plot(s.threshold,s.fraction*100,c=color,label={'JSroot':'√JS₂'}.get(metric,metric))
        ax.set(title=title,xlabel='Расстояние',xlim=(0,.55 if key=='altai' else .32),
               ylabel='Доля всех обучающих пар, %',ylim=(0,101))
        ax.legend(frameon=False)
        cert=pd.read_csv(root/'all_pair_certificate.csv')
        axis=axes[1,col]
        dim=14 if key=='altai' else 4
        for field,label,color in [('q95','Обучающие ТИК',COLORS[0]),('probe_q95','Проверочные ТИК',COLORS[1])]:
            axis.plot([*cert['size'],dim-1],[*(cert[field]*100),0],marker='o',label=label,color=color)
        axis.set(xlabel='Независимая размерность (последняя точка — полный профиль)',
                 ylabel='95-й процентиль потери TV, п. п.',xticks=range(1,dim,2 if dim>4 else 1))
        axis.legend(frameon=False)
        c=pd.read_csv(root/'cluster_summary.csv')
        axis=other[col]
        for method,color in zip(['full','exact'],COLORS):
            z=c[(c.task=='transfer')&(c.method==method)&(c.metric=='TV')&
                (c.algorithm=='complete')&(c.level!='height')]
            axis.plot(z.level.astype(int),z['F_0.05']*100,marker='o',label=LABEL[method],c=color)
        axis.set(title=title,xlabel='Число обучающих групп',ylabel='Доля близких пар, %',
                 xticks=CFG['fixed_k'],ylim=(0,103))
        axis.legend(frameon=False,loc='best')
    for ax in [*axes.flat,*other]:
        ax.grid(axis='y',alpha=.22)
    fig.savefig(ROOT/'metrics_and_loss.png',dpi=160)
    fig2.savefig(ROOT/'complete_linkage_transfer.png',dpi=160)
    plt.close('all')


def tables():
    doc=['# Численные результаты пилота','Коды участников расшифрованы в [атласе пар](PAIRS.md). В таблице полных распределений все три расстояния даны по шкале [0,1]. В столбцах с пометкой «п. п.» указано 100 × TV или 100 × потеря TV. Символ F означает долю внутрикластерных пар с полным TV ≤ 0,05. Общая F использует равный вес УИК с доступной парой. Покрытие считается от всех УИК.']
    for key,title in NAMES.items():
        root=ROOT/key
        def read(file):return pd.read_csv(root/(file+'.csv'))
        data=read('metric_summary')
        doc+=['## '+title,'### Полные распределения',table(
            ['Метрика','Пар','Среднее','Медиана','Q90','Q95','Максимум'],
            ([r.metric,r.pairs,*[num(x,4) for x in (r['mean'],r.q50,r.q90,r.q95,r.q100)]] for _,r in data.iterrows()))]
        agree=read('metric_agreement')
        doc.append(table(['Пара метрик','ρ Спирмена','Соседи 5, %','Соседи 10, %','Соседи 20, %'],
                    ([r['first']+' / '+r['second'],num(r.spearman,4),*[num(100*r['overlap_'+str(k)],1) for k in (5,10,20)]] for _,r in agree.iterrows())))
        cert=read('all_pair_certificate')
        doc+=['### Оптимум по всем обучающим парам',table(['Размер S','Масок','Список S','Q95 обучения, п. п.','Q95 проверки, п. п.','Средняя потеря на проверке, п. п.','Масок отсечено'],
                    ([r['size'],r.candidates,r.selected,num(100*r.q95,3),num(100*r.probe_q95,3),num(100*r.probe_mean,3),r.skipped_leaves_by_bound] for _,r in cert.iterrows()))]
        geom=read('probe_geometry'); geom=geom[geom.metric=='TV']
        if key=='rostov':
            allsets=geom[geom.method.str.startswith('all_')]
            doc+=['### Все десять сокращений президентского профиля на проверочных УИК',table(
                ['Список S','Q95 потери, п. п.','Совпали соседи из 10, %','Ложные среди близких при 5 п. п., %'],
                ([r.selected,num(100*r.q95_loss),num(100*r.overlap_10,1),num(100*r['false_among_close_0.05'],1)] for _,r in allsets.iterrows()))]
        doc+=['### Одинаковая размерность сокращения',table(
            ['Метод','Список S','Средняя потеря, п. п.','Q95, п. п.','Максимум, п. п.','Соседи из 10, %','Ложные пары при 5 п. п. / признанные близкими'],
            ([LABEL[r.method],r.selected,num(100*r.mean_loss),num(100*r.q95_loss),num(100*r.max_loss),
              num(100*r.overlap_10,1),f"{round(r['n_close_0.05']*r['false_among_close_0.05'])} / {int(r['n_close_0.05'])}"]
              for _,r in geom[geom.method.isin(LABEL)].iterrows()))]
        clusters=read('cluster_summary')
        z=clusters[(clusters.task=='transfer')&(clusters.level=='12')&(clusters.metric=='TV')]
        st=read('stability')
        z=z.merge(st,on=['method','algorithm'])
        doc+=['### Перенос из 12 обучающих групп на новые ТИК',table(
            ['Метод','Кластеризатор','Занято групп','F, %','Худшая F, %','Q95, п. п.','Покрытие однородными группами ≥5, %','ARI','Покрытие устойчивыми однородными ≥5, %'],
            ([LABEL[r.method],r.algorithm,r.k_observed,num(100*r['F_0.05'],1),num(100*r['worst_F_0.05'],1),num(100*r.q95),
             num(100*r['coverage_good_min5_0.05'],1),num(r.ari_mean,3),num(100*r.coverage_stable_good_min5,1)] for _,r in z.iterrows()))]
        z=clusters[(clusters.method.isin(['full','exact']))&(clusters.level=='height')]
        doc+=['### Полная связь со срезом на 5 п. п.',table(
            ['Опыт','Признаки','Групп при построении','Занято','Одиночки','F, %','Диаметр в полном TV, п. п.','Покрытие однородными ≥5, %'],
            ([r.task,LABEL[r.method],r.k_fit,r.k_observed,r.singletons,num(100*r['F_0.05'],1),num(100*r.diameter),
              num(100*r['coverage_good_min5_0.05'],1)] for _,r in z.iterrows()))]
        auto=read('automatic_k');auto=auto[(auto.metric=='TV')&(auto.task=='transfer')]
        doc+=['### Автоматический выбор k на обучении',table(
            ['Метод','Кластеризатор','k','Цель покрытия достигнута в обучении','F на проверке, %','Покрытие на проверке, %'],
            ([LABEL[r.method],r.algorithm,r.k,'да' if r.feasible else 'нет',num(100*z['F_0.05'],1),
              num(100*z['coverage_good_min5_0.05'],1)] for _,r in auto.iterrows()
             for _,z in clusters[(clusters.task=='transfer')&(clusters.method==r.method)&(clusters.metric=='TV')&
                          (clusters.algorithm==r.algorithm)&(clusters.level==str(r.k))].iterrows()))]
    (HERE/'TABLES.md').write_text('\n\n'.join(doc)+'\n')


if __name__=='__main__':
    atlas()
    tables()
    charts()
