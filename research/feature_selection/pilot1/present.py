"""Build the pair atlas from whole-dataset CSV."""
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
    doc=['# Реальные пары УИК','Пары выбраны среди всех УИК соответствующего массива. Для TV использованы ориентиры 0,001, 0,015, 0,04, 0,08 и 0,20. Отдельно показаны минимальный и максимальный H среди пар с TV от 0,049 до 0,051. Это целенаправленные иллюстрации шкалы и её расхождений. Их частота в атласе не характеризует частоту в массиве.']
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
                  table(['УИК','Действительные','Голоса по участникам','Доли, %'],[
                     [r['uik_'+t],r['valid_'+t],
                      ' · '.join(map(str,json.loads(r['counts_'+t]))),
                      ' · '.join(num(x) for x in json.loads(r['percent_'+t]))] for t in ('a','b')])]
            p,q=[np.array(json.loads(r['counts_'+t]))/r['valid_'+t] for t in ('a','b')]
            j=np.argmax(abs(p-q)); h=np.argmax((np.sqrt(p)-np.sqrt(q))**2)
            yes=[str(int(100*t)) for t in CFG['tv_scenarios'] if r.TV<=t+1e-12]
            doc.append(f'TV = {num(100*r.TV,3)} п. п., H = {num(r.H,4)}, √JS₂ = {num(r.JSroot,4)}. '
                       f'Наибольшая разность долей у участника № {j+1} ({num(100*p[j])}% и {num(100*q[j])}%). '
                       f'Наибольший вклад в квадрат H у участника № {h+1}. '
                       +'Из порогов 2, 5 и 10 п. п. пройдены '+(', '.join(yes)+' п. п.' if yes else '0 из 3.')+
                       f' Положение пары по рангу снизу среди всех пар массива составляет {num(r.percentile_TV,3)}% для TV и {num(r.percentile_H,3)}% для H.')
    (HERE/'PAIRS.md').write_text('\n\n'.join(doc)+'\n')


def render():
    atlas()
    report=['# Кластеризация всех УИК двух пилотных массивов',
            'Единица наблюдения — УИК. Думский массив Алтайского края и президентский массив Ростовской области кластеризованы по отдельности. На каждом варианте разбиения каждая исходная пригодная УИК получает ровно одну метку. Основные результаты описывают наблюдаемые массивы. Независимая проверка запланирована на новых файлах.',
            'При отборе сохраняются доли выбранных участников и сумма остальных. Если в остатке A — сумма положительных изменений между УИК, а B — сумма модулей отрицательных изменений, то потеря TV равна min(A,B). Точный оптимум для каждого размера проверен на всех парах данного файла. [Формулы](THEORY.md) · [Исходные голоса для реальных пар](PAIRS.md) · [Подробные сравнения](TABLES.md)']
    tables=['# Результаты на полных массивах',
            'TV указано в процентных пунктах перераспределённой массы там, где столбец помечен «п. п.». F — вероятность того, что полное TV двух разных УИК данной группы не превышает 5 п. п. Общая F взвешена по числу УИК в группах с доступной парой. Покрытие учитывает все УИК, включая одиночки.']
    fig,axes=plt.subplots(2,2,figsize=(10.8,7),layout='constrained')
    for col,(key,title) in enumerate(NAMES.items()):
        root=ROOT/key
        def read(stem):return pd.read_csv(root/(stem+'.csv'))
        info=json.loads((root/'run.json').read_text())
        geo=read('geometry'); g=geo[(geo.metric=='TV')&(geo.method=='exact')].iloc[0]
        c=read('cluster_summary')
        fixed=c[(c.metric=='TV')&(c.algorithm=='complete')&(c.level=='12')]
        base=fixed[fixed.method=='full'].iloc[0]; reduced=fixed[fixed.method=='exact'].iloc[0]
        h=c[(c.metric=='TV')&(c.algorithm=='complete')&(c.level=='height')&(c.method=='full')].iloc[0]
        st=read('stability')
        r=st[(st.method=='exact')&(st.algorithm=='complete')].iloc[0]
        report+=['## '+title,
                 f"Число УИК — {info['n']:_}. Число различных пар — {info['pairs']:_}.".replace('_',' '),
                 f"При сохранении долей участников с номерами {', '.join(g.selected.split())} средняя потеря TV составила {num(100*g.mean_loss)} п. п., Q95 — {num(100*g.q95_loss)} п. п., максимум — {num(100*g.max_loss)} п. п. Среди {int(g['n_close_0.05'])} пар в радиусе 5 п. п. после объединения {int(g['n_false_0.05'])} вышли за этот радиус в полном профиле ({num(100*g['false_rate_0.05'],1)}%). Сохранилось {num(100*g.overlap_10,1)}% исходных десяти ближайших соседей.",
                 f"При полной связи и k=12 общая F для полного профиля составляет {num(100*base['F_0.05'])}%, после отбора — {num(100*reduced['F_0.05'])}%. Худшая F среди групп с парой составляет {num(100*base['worst_F_0.05'],1)}% и {num(100*reduced['worst_F_0.05'],1)}% соответственно. При срезе по диаметру 5 п. п. в полном профиле число групп равно {h.k_observed}, число одиночек — {h.singletons}.",
                 f"В восьми сценарных повторах участвовали все {info['n']} УИК. Для точного отбора при k=12 и полной связи средний ARI повторов с исходным разбиением — {num(r.mean_ari_to_original,3)}. Средний Jaccard наборов признаков между повторами — {num(r.mean_jaccard_masks,3)}.",
                 f"[Метки каждой УИК во всех вариантах](results/{key}/assignments.csv) · [Показатели каждой группы](results/{key}/clusters.csv) · [Проверка устойчивости](results/{key}/stability.csv)"]
        tables+=['## '+title,'### Полные исходные распределения',table(['Метрики','Ранговая корреляция','Пересечение 10 соседей, %'],
                    ([v['first']+' / '+v['second'],num(v.spearman,3),num(100*v.overlap_10,1)] for _,v in read('metric_agreement').iterrows())),
                 '### Оптимумы на всех парах',table(['Размер S','Участники','Рассмотрено масок','Пар','Средняя потеря, п. п.','Q95, п. п.'],
                    ([v['size'],v.selected,v.candidates,v.pairs,num(100*v['mean'],3),num(100*v.q95,3)] for _,v in read('all_pair_certificate').iterrows())),
                 '### Геометрия сокращений',
                 table(['Метод / маска','Отдельные участники','Q95, п. п.','Максимум, п. п.','Ложные среди признанных близкими, %','Соседи из 10, %'],
                    ([LABEL.get(v.method,v.method),v.selected,num(100*v.q95_loss),num(100*v.max_loss),num(100*v['false_rate_0.05'],1),num(100*v.overlap_10,1)] for _,v in geo[geo.metric=='TV'].iterrows())),
                 '### При одинаковом k=12',table(['Признаки','Алгоритм','УИК','Общая F, %','Худшая F, %','Покрытие группами ≥5 с F≥90%, %','ARI к исходному разбиению'],
                    ([LABEL[v.method],v.algorithm,v.n,num(100*v['F_0.05'],1),num(100*v['worst_F_0.05'],1),num(100*v['coverage_good_min5_0.05'],1),num(v.mean_ari_to_original,3)]
                     for _,v in c[(c.metric=='TV')&(c.level=='12')].merge(st[['method','algorithm','mean_ari_to_original']],on=['method','algorithm']).iterrows())),
                 f"[Все уровни и метрики](results/{key}/cluster_summary.csv) · [Автоматический выбор числа групп](results/{key}/automatic_k.csv) · [Контрольные суммы и версии](results/{key}/run.json)"]
        curve=read('distance_cdf')
        ax=axes[0,col]
        for m,color in zip(['TV','H','JSroot'],COLORS):
            o=curve[curve.metric==m]
            ax.plot(o.threshold,o.fraction*100,label={'JSroot':'√JS₂'}.get(m,m),color=color)
        ax.set(title=title,xlabel='Расстояние',ylabel='Доля всех пар, %',xlim=(0,.5 if key=='altai' else .3))
        ax.legend(frameon=False)
        ax=axes[1,col]
        for method,color in zip(['full','exact'],COLORS):
            o=c[(c.metric=='TV')&(c.algorithm=='complete')&(c.method==method)&(c.level!='height')]
            ax.plot(o.level.astype(int),100*o['F_0.05'],color=color,marker='o',label=LABEL[method])
        ax.set(xlabel='Число групп',ylabel='Общая F при 5 п. п., %',ylim=(0,102),xticks=CFG['fixed_k']); ax.legend(frameon=False)
    report+=['![Полные расстояния и однородность при изменении числа групп](results/full_arrays.png)',
             '## Как воспроизвести',
             'Запустить аудит, описанный в задании, затем из папки пилота выполнить команды ниже. Входными полями служат номер УИК, номер исходной строки, действительные бюллетени и голоса за каждого участника. Рабочие массивы каждого запуска содержат все пригодные УИК файла.',
             '```text\npython run.py --tables <каталог_рабочих_таблиц>\npython verify.py --tables <каталог_рабочих_таблиц>\npython present.py\n```',
             'F — доля пар УИК с полным TV до 5 п. п. В общей F каждая УИК с доступной парой получает равный вес. Одиночки учтены в покрытии. Сравнивались дисперсия, Laplacian Score и выбор по Q95 потери TV с дополнительным критерием средней потери. Для 14 партий начальная оценка выполнена на 4 096 парах, затем каждый оптимум проверен методом ветвей и границ на всех парах. Использовались полная и средняя связь и алгоритм K-Medoids при k=3, 6, 12 и 24. Для автоматического выбора рассмотрено наименьшее k, где минимум 90% УИК находятся в группах от пяти участков с F≥90%. Недостижимость отмечена в automatic_k.csv. Срез по высоте 0,05 проверен отдельно.',
             'Параметры 2/5/10 п. п., 90% пар и k=12 приведены для сопоставимости сценариев. Для проверки устойчивости в каждой УИК выбирали без возвращения около 80% её действительных бюллетеней (минимум один), повторяли отбор и кластеризацию. Все исходные УИК присутствуют в каждом повторе. Независимая оценка переносимости потребует новых файлов после фиксации правил.']
    (HERE/'REPORT.md').write_text('\n\n'.join(report)+'\n')
    (HERE/'TABLES.md').write_text('\n\n'.join(tables)+'\n')
    fig.savefig(ROOT/'full_arrays.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    render()
