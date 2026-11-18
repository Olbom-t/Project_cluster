"""Generate the reading tables, workbook and coverage curves from the saved calculations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xlsxwriter

ROOT = Path(__file__).resolve().parent
CASES = {'altai':'Алтай, Дума', 'rostov':'Ростов, президент'}
METHODS = {'full':'Полный', 'variance_drop':'Дисперсия, исключение', 'variance_pool':'Дисперсия, остаток',
           'laplacian_drop':'Laplacian, исключение', 'laplacian_pool':'Laplacian, остаток',
           'mean_pool':'Минимум средней потери', 'multi':'Два уровня, до проверки устойчивости'}
HEAD = {'dataset':'Массив', 'method':'Метод', 'selected':'Сохранённые номера', 'm':'Явных долей', 'k':'Кластеров',
        'columns':'Столбцов', 'dimension':'Размерность', 'representation':'Представление', 'repr':'Представление',
        'mask':'Код набора', 'cluster':'Кластер', 'mode':'Выбор k', 'n':'УИК', 'pairs':'Пар', 'mean':'Среднее',
        'median':'Медиана', 'q90':'Q90', 'q95':'Q95', 'q99':'Q99', 'maximum':'Максимум', 'diameter':'Диаметр',
        'risk_5':'Доля ложных при 5', 'local10':'Сохранено из 10 соседей', 'coverage':'Покрытие',
        'singletons':'Одиночек', 'covered_uik':'Охвачено УИК', 'F_overall':'Доля близких внутри всех групп',
        'worst_F':'Худшая доля близких', 'good_clusters':'Прошло групп', 'utility':'Внутри сохранено соседей U',
        'ari':'Средний ARI', 'mean_best_J':'Средний лучший Жаккар', 'alpha':'Доля пар α', 'tau':'Порог TV τ',
        'scenario':'Сценарий', 'groups':'Кластеров', 'number':'Номер', 'component':'Участник',
        'source_line':'Строка источника', 'uik':'УИК', 'sources':'Источники набора',
        'pareto_geometry':'На фронте геометрии', 'pareto_partition':'На фронте разбиений',
        'min_size':'Мин. размер', 'median_size':'Медианный размер', 'max_size':'Макс. размер',
        'ARI_cond':'ARI при фикс. составе', 'mask_jaccard':'Совпадение состава, Жаккар'}
PERCENT = {'coverage','utility','local10','risk_5','F_overall','worst_F','alpha','singleton_cluster_fraction',
           'uik_singleton_fraction','max_risk','cover_ceiling','minimum','min_coverage', 'mean_best_J','mask_jaccard',
           'F2','F3','F5','F7','F10'}
DISTANCE = {'mean','median','q90','q95','q99','maximum','diameter','tau','max_q99','tv','target','epsilon'}


def summarize(key):
    folder = ROOT/'results'/key
    geo = pd.read_csv(folder/'geometry.csv')
    p = pd.read_csv(folder/'partitions.csv')
    st = pd.read_csv(folder/'stability_repeats.csv')
    st = st[st.ballot_fraction.eq(.8) & st.name.ne('conditional_mask')]
    decision = json.loads((folder/'decision.json').read_text())
    rows = []
    for code, name in METHODS.items():
        method, _, rep = code.partition('_')
        rep = rep or 'pool'
        if method in ('full', 'multi'):
            k = decision['full' if method == 'full' else 'initial']
        else:
            h = geo[(geo['repr']==rep) & (geo.m==decision['full'].bit_count()//2)]
            k = h[h.sources.map(lambda x:method in x.split('|'))].iloc[0]['mask']
        subset = p[(p['mask']==k)&(p.representation==rep)].copy()
        metrics = geo[(geo['mask']==k)&(geo['repr']==rep)].iloc[0]
        for col in ('mean','q95','q99','maximum','risk_5','local10'):
            subset[col] = metrics[col]
        scores = st[st.name==code].groupby('mode')[['ari','mask_jaccard']].mean()
        subset = subset.merge(scores,on='mode')
        subset.insert(0,'method',name)
        rows.append(subset)
    return pd.concat(rows,ignore_index=True)


def draw():
    fig, axes = plt.subplots(1,2,figsize=(11,4.5),sharey=True,layout='constrained')
    for ax,(key,title) in zip(axes,CASES.items()):
        d = ROOT/'results'/key
        decision = json.loads((d/'decision.json').read_text())
        g = pd.read_csv(d/'geometry.csv')
        half = g[(g.m==decision['full'].bit_count()//2)&(g['repr']=='pool')&g.sources.str.contains('mean')].iloc[0]['mask']
        cuts = pd.read_csv(d/'all_cuts.csv.gz')
        for mask,label,color in [(decision['full'],'Полный профиль','#184d72'),(half,'Половина долей и остаток','#ad5628')]:
            part = cuts[(cuts['mask']==mask)&(cuts.representation=='pool')]
            ax.plot(part.k,part.coverage*100,lw=1.3,color=color,label=label)
        ad = pd.read_csv(d/'adaptive.csv')
        ad = ad[ad['mask']==decision['full']].drop_duplicates('k')
        ax.scatter(ad.k,ad.coverage*100,s=44,marker='D',color='#3d7965',label='Разная глубина ветвей',zorder=4)
        ax.set(xscale='log',xlabel='Число групп (логарифмическая шкала)',title=title,ylim=(-2,102))
        ax.grid(alpha=.18)
    axes[0].set_ylabel('УИК в прошедших группах, %')
    axes[0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Покрытие при TV ≤ 5 п. п. у ≥ 90% внутригрупповых пар')
    fig.savefig(ROOT/'coverage.png',dpi=180)
    plt.close(fig)


def workbook():
    wb = xlsxwriter.Workbook(ROOT/'TABLES.xlsx', {'constant_memory':True,'strings_to_formulas':False,'strings_to_urls':False})
    header = wb.add_format({'bold':True,'font_color':'white','bg_color':'#245064','text_wrap':True,'valign':'vcenter'})
    pct = wb.add_format({'num_format':'0.00%'})
    dist = wb.add_format({'num_format':'0.000%'})
    num = wb.add_format({'num_format':'0.0000'})
    def sheet(name, frame):
        ws = wb.add_worksheet(name)
        ws.freeze_panes(1,1)
        ws.write_row(0,0,[HEAD.get(c,c) for c in frame.columns],header)
        ws.set_row(0,36)
        ws.autofilter(0,0,len(frame),len(frame.columns)-1)
        for col,field in enumerate(frame.columns):
            width = 43 if field in ('method','selected','sources','counts1','counts2') else 20
            if field in ('component','Пояснение'):width=90
            ws.set_column(col,col,width)
        for i,row in enumerate(frame.itertuples(index=False,name=None),1):
            for j,(field,value) in enumerate(zip(frame.columns,row)):
                if pd.isna(value):continue
                fmt = pct if field in PERCENT or field.startswith('risk_') else dist if field in DISTANCE else num if isinstance(value,float) and not value.is_integer() else None
                ws.write(i,j,value,fmt)
    def combined(file):
        frames=[]
        for key,title in CASES.items():
            a=pd.read_csv(ROOT/'results'/key/file)
            a.insert(0,'dataset',title)
            frames.append(a)
        return pd.concat(frames,ignore_index=True)
    notes = [
        ('Единица','Одна строка исходного рабочего массива — одна УИК. Оба массива кластеризуются отдельно и целиком.'),
        ('Обозначения','Номера сохранённых долей расшифрованы на листе «Участники». pool — объединение остальных, drop — исключение с исходным знаменателем.'),
        ('Единицы','Для TV и потерь показано 100 × расстояние. Так, 5,000% читается как 5 процентных пунктов перераспределённой массы. H и ARI безразмерны.'),
        ('Покрытие','Доля всех УИК, вошедших в группы размера ≥2, в которых доля близких пар ≥α. Пустая ячейка у одиночки означает отсутствие пар.'),
        ('Срез','fixed — k=12. auto — максимум U на глобальных срезах. Сценарии cap и target используют разные глубины ветвей одного дерева.'),
        ('Устойчивость','ARI в сводке — повторный отбор и кластеризация при 80% голосов. В листах групп Жаккар условен на фиксированный состав признаков.'),
        ('Решение','После проверки устойчивости сохранены все 14 партий и все 4 кандидата. До проверки на Алтае выбран код 13311, объединяющий доли №11 и №12.'),
        ('Навигация','Сравнение — сводка методов. Глобальные группы — все кластеры и характеристики. Практические группы и Метки — результаты адаптивного среза.'),
    ]
    sheet('Как читать',pd.DataFrame(notes,columns=['Тема','Пояснение']))
    comparison = pd.concat([summarize(k).assign(dataset=v) for k,v in CASES.items()],ignore_index=True)
    comparison.insert(0,'dataset',comparison.pop('dataset'))
    sheet('Сравнение',comparison)
    sheet('Участники',pd.DataFrame([{'dataset':v,'number':int(i),'component':s} for k,v in CASES.items()
        for i,s in json.loads((ROOT.parent/'pilot1'/'results'/k/'components.json').read_text()).items()]))
    for title,file in [('Геометрия','geometry_front.csv'),('Разбиения','partition_front.csv'),
                       ('Глобальные группы','cluster_quality_and_stability.csv.gz'),('Практические группы','adaptive_detailed_clusters.csv'),
                       ('Практические решения','adaptive_outputs.csv'),('Метки','practical_assignments.csv'),
                       ('Минимальное k','adaptive_minimum_k.csv'),('Сетка фикс разбиений','sensitivity.csv'),
                       ('Сетка с выбором k','sensitivity_reoptimized.csv'),('Границы покрытия','universal_bounds.csv'),
                       ('Допуски отбора','budget_sensitivity.csv'),('Срезы вне допусков','relaxed_partitions.csv'),
                       ('Выбор при иных допусках','relaxed_budget_choices.csv'),('Гарантии пар','guarantee.csv'),('Примеры УИК','examples.csv'),
                       ('Устойчивость','stability_repeats.csv'),('Устойчивость адаптивная','adaptive_stability.csv'),
                       ('Алгоритмы','alternative_algorithms.csv'),('Инициализации','random_starts.csv')]:
        sheet(title,combined(file))
    wb.close()


def reading_tables():
    lines=['# Численные результаты по двум полным массивам', '',
        'TV и потери в таблицах указаны в процентных пунктах. Покрытие относится ко всем УИК. Номера участников соответствуют исходному порядку бюллетеня. В таблицах срезов ARI усреднён по восьми изменениям по 80% голосов с повторным отбором. Значок «—» соответствует отсутствию пар или неприменимости показателя.', '']
    def table(headers, rows):
        lines.extend(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |'])
        for row in rows:lines.append('| '+' | '.join(str(x) for x in row)+' |')
        lines.append('')
    def pct(v):
        return '—' if pd.isna(v) else f'{v*100:.2f}'
    def val(v):
        return '—' if pd.isna(v) else f'{v:.3f}'
    for key,title in CASES.items():
        folder=ROOT/'results'/key
        g=pd.read_csv(folder/'geometry.csv')
        p=summarize(key)
        decision=json.loads((folder/'decision.json').read_text())
        full=decision['full']
        lines.extend(['## '+title,'','### Составы и потери при сопоставимой мощности базовых методов',''])
        tab=p[p['mode']=='fixed']
        table(['Метод','Номера','Столбцов / размерность','Средняя','Q95','Q99','Макс.','Ложных, %','Соседи-10, %'],
              [(r.method,r.selected,f'{r.columns} / {r.dimension}',pct(r.mean),pct(r.q95),pct(r.q99),pct(r.maximum),pct(r.risk_5),pct(r.local10)) for r in tab.itertuples()])
        lines.extend(['### Срезы дерева полной связи',''])
        table(['Метод','Срез','k','Размер мин / мед / макс','Одиночек','Прошло групп','Охвачено УИК','Покрытие, %','Все пары F5, %','Худшая F5, %','U','ARI'],
              [(r.method,r.mode,r.k,f'{r.min_size} / {r.median_size:g} / {r.max_size}',r.singletons,r.good_clusters,r.covered_uik,pct(r.coverage),pct(r.F_overall),pct(r.worst_F),val(r.utility),val(r.ari)) for r in p.itertuples()])
        lines.extend(['### Оптимум для каждого числа явно сохранённых долей',''])
        cert=pd.read_csv(ROOT.parent/'pilot1'/'results'/key/'all_pair_certificate.csv',dtype={'selected':str})
        opt=g[(g['repr']=='pool')&g.sources.map(lambda x:'mean' in x.split('|'))].set_index('m')
        table(['Явных долей','Мин. Q95, затем средняя: номера','Q95','Средняя','Мин. средней: номера','Средняя','Q95'],
              [(r.size,r.selected,pct(r.q95),pct(r.mean),opt.loc[r.size,'selected'],pct(opt.loc[r.size,'mean']),pct(opt.loc[r.size,'q95'])) for r in cert.itertuples()])
        lines.extend(['### Чувствительность полного профиля','',
            'В ячейке указаны покрытие при фиксированном k=12, затем оптимальное глобальное k и покрытие при его повторном выборе. Покрытие в процентах.',''])
        fixed=pd.read_csv(folder/'sensitivity.csv');fixed=fixed[(fixed['mask']==full)&(fixed['mode']=='fixed')]
        auto=pd.read_csv(folder/'sensitivity_reoptimized.csv');auto=auto[auto['mask']==full]
        joined=fixed.merge(auto,on=['tau','alpha'],suffixes=('_fixed','_auto'))
        table(['TV, п. п.','α=80%','α=90%','α=95%','α=100%'],
              [(round(100*t),*[f'{pct(r.coverage_fixed)} / k={r.k_auto}, {pct(r.coverage_auto)}' for r in grp.sort_values('alpha').itertuples()])
               for t,grp in joined.groupby('tau')])
        lines.extend(['### Реальные пары около порогов',''])
        ex=pd.read_csv(folder/'examples.csv')
        table(['УИК','УИК','TV, п. п.','Хеллингер','Голоса первой','Голоса второй'],
              [(r.uik1,r.uik2,pct(r.tv),val(r.H),r.counts1,r.counts2) for r in ex.itertuples()])
        lines.extend(['### Однородность каждой группы при k=12','',
                      'Жаккар — среднее наилучшее совпадение данной исходной группы с группами повторного разбиения при сохранённом составе признаков. Для одиночки это повторяемость назначения, а показатели пар отсутствуют.',''])
        detail=pd.read_csv(folder/'cluster_quality_and_stability.csv.gz')
        half=int(p[(p.method==METHODS['mean_pool'])].iloc[0]['mask'])
        def cluster_table(c):
            table(['Группа','УИК','Пар','Среднее','Медиана','Q90','Q95','Макс.','F5, %','Жаккар'],
                  [(r.cluster,r.n,r.pairs,pct(r.mean),pct(r.median),pct(r.q90),pct(r.q95),pct(r.diameter),pct(r.F5),val(r.mean_best_J)) for r in c.itertuples()])
        for k,subtitle in ((full,'Полный состав'),(half,'Минимум средней потери, половина долей')):
            lines.extend(['#### '+subtitle,''])
            cluster_table(detail[(detail['mask']==k)&(detail.representation=='pool')&(detail['mode']=='fixed')])
        if key=='rostov':
            lines.extend(['### Все группы решения с максимальным покрытием при лимите 24',''])
            adaptive=pd.read_csv(folder/'adaptive_detailed_clusters.csv')
            cluster_table(adaptive[(adaptive['mask']==full)&(adaptive.scenario=='cap_24')])
        lines.extend(['Все варианты, метки УИК, показатели каждой группы и устойчивость при возмущении голосов доступны в [книге таблиц](TABLES.xlsx) и в [каталоге расчётов](results/'+key+'/).',''])
    (ROOT/'TABLES.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    reading_tables()
    draw()
    workbook()
