"""Produce the evidence tables, research figure and readable workbook."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
PILOTS={'altai':'Алтайский край, Дума','rostov':'Ростовская область, президент'}
I=pd.read_csv(ROOT.parent/'inventory.csv')
Q=[.10,.50,.90]


def rows_markdown(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])+'\n'


def frac(v):
    return f'{100*v:.2f}'.replace('.',',')


def dec(v):
    return f'{v:.3f}'.replace('.',',')


def make_dev():
    texts=['# Два разработческих массива','']
    frames={}
    def add(title,key,z):
        frames.setdefault(title,[]).append(z.assign(массив=PILOTS[key]))
    for key,title in PILOTS.items():
        d=ROOT/'results'/key
        texts.extend(['## '+title,''])
        obj=pd.read_csv(d/'objectives_by_size.csv')
        texts.extend(['### Сравнение целей A, Б и В для каждой размерности','',
            'A минимизирует среднюю потерю. Б минимизирует долю ложных сближений и при равенстве лучше сохраняет ближайшее окружение. В максимизирует покрытие при лимите 30 групп, далее общую долю близких внутригрупповых пар. Геометрический фильтр отключён при сравнении целей. В таблице представлены совпадение набора и ARI с повторным выбором состава в восьми опытах с сохранением 95% голосов.',''])
        texts.append(rows_markdown(['Цель','Номера сохранённых долей','Столбцов / размерность','Средняя / Q99 / макс. TV, п. п.','Ложные, %','Соседи с допуском 0,1 п. п., %','k / одиночки','Покрытие, %','Близких пар, %','Совпадение набора, %','ARI'],
            [('Б' if r.rule=='B' else 'В' if r.rule=='C' else 'А',r.selected,f'{r.columns} / {r.dim}',f'{frac(r.mean)} / {frac(r.q99)} / {frac(r.maximum)}',frac(r.risk),
              frac(r.near_01),f'{r.k} / {r.singletons}',frac(r.coverage),frac(r.F),frac(r.exact),dec(r.ari_reselect)) for r in obj.itertuples()]))
        z=pd.read_csv(d/'single_effects.csv')
        texts.extend(['### Исключение ровно одной доли','',
             'Прямое исключение с исходным знаменателем. Δ — разность с полным профилем. При переносе единственной исключаемой доли в «Остальные» она просто переименовывается, все расстояния сохраняются.',''])
        texts.append(rows_markdown(['№','Участник','Средняя / Q99, п. п.','Ложные, %','Соседи с допуском, %','Δ покрытия, п. п.','Δ доли близких пар, п. п.','Δ ARI'],
            [(r.removed,r.component,frac(r.mean)+' / '+frac(r.q99),frac(r.risk),frac(r.near_01),frac(r.coverage_delta),frac(r.F_delta),dec(r.ari_delta)) for r in z.itertuples()]))
        e=pd.read_csv(d/'thresholds.csv')
        texts.extend(['### Граф близости и выбор порога',''])
        texts.append(rows_markdown(['Порог','TV, п. п.','Рёбра','Изолированы','Компонент','Крупнейшая','k среза по диаметру','k при максимуме U','Покрытие U, %','Покрытие при K≤30 по своему / по 5 п. п., %'],
            [(r.scenario,frac(r.tau),r.edges,r.isolated,r.components,r.largest,r.height_cut_k,r.U_opt_k,frac(r.U_opt_coverage),
              frac(r.adaptive_coverage)+' / '+frac(r.absolute_coverage)) for r in e.itertuples()]))
        z=pd.read_csv(d/'intensity.csv',dtype={'level':str})
        grouped=z.groupby(['fraction','scope','level']).ari.agg(mean='mean',sd='std',q10=lambda x:x.quantile(.1),
            median='median',q90=lambda x:x.quantile(.9),minimum='min',maximum='max',repeats='size').reset_index()
        grouped.to_csv(d/'intensity_summary.csv',index=False)
        texts.extend(['### Разброс ARI для полного профиля',''])
        texts.append(rows_markdown(['Сохранено голосов','Срез','Повторов','Средний ARI','SD','Q10 / медиана / Q90'],
            [(frac(r.fraction)+'%',r.level,r.repeats,dec(r.mean),dec(r.sd),' / '.join(map(dec,[r.q10,r.median,r.q90])))
             for r in grouped[(grouped.scope=='all')&grouped.level.isin(['optU','cap30'])].itertuples()]))
        levels=pd.read_csv(d/'levels.csv')
        texts.extend(['### Изменение детализации',''])
        texts.append(rows_markdown(['Режим','Заданный k или лимит','Получено k','Одиночек','Мин. / медиана / макс.','Покрытие, %','Близких пар, %'],
            [(r.rule,r.level,r.k,r.singletons,f'{r.min_size} / {r.median_size:g} / {r.max_size}',frac(r.coverage),frac(r.F)) for r in levels.itertuples()]))
        jj=pd.read_csv(d/'group_repeats.csv.gz')
        jj=jj.groupby(['fraction','level','cluster','n']).J.agg(mean='mean',q10=lambda x:x.quantile(.1),q90=lambda x:x.quantile(.9)).reset_index()
        jj.to_csv(d/'group_stability.csv',index=False)
        for tab,name in [('Цели по мощности','objectives_by_size'),('Критерий η²','alternative_eta'),('Все кандидаты пилота','candidates'),('Удаление одного','single_effects'),
                         ('Все пары агрегирования','pair_merges'),('Старые фильтры','previous_gates'),('Пороги','thresholds'),
                         ('Распределения TV','distances'),('Детализация','levels'),('Алгоритмы','linkages'),
                         ('Интенсивность','intensity_summary'),('Устойчивость групп пилота','group_stability'),('Размер УИК и одиночки','singleton_diagnosis')]:
            add(tab,key,pd.read_csv(d/(name+'.csv')))
    (ROOT/'PILOT_TABLES.md').write_text('\n'.join(texts))
    return {title:pd.concat(v,ignore_index=True) for title,v in frames.items()}


def make_transfer(revision=False):
    results_root=ROOT/'revision31' if revision else ROOT
    frames={}; summaries=[]; naming=[]; guard=[]; docs=['# Результаты по всем 12 массивам','']
    for i,row in I.iterrows():
        key=f'{i+1:02d}';folder=results_root/'transfer'/key
        s=json.loads((folder/'summary.json').read_text())
        tag=row.region+', '+row.election
        # Exact source labels per array are preserved in the summary JSON, even if spelling differs.
        kept=s['selected'];rest=s['pooled']
        ids=lambda k:' '.join(str(j+1) for j in range(s['d']) if k & 1<<j)
        for j in range(s['d']):
            is_kept=bool(s['final']&1<<j)
            src=kept if is_kept else rest
            prior=sum(bool(s['final']&1<<h)==is_kept for h in range(j))
            naming.append(dict(массив=tag,номер=j+1,участник=src[prior],группа='сохранён' if is_kept else 'Остальные'))
        record={k:v for k,v in s.items() if not isinstance(v,list)}
        record.update(dataset=tag,id=key,phase='разработка' if revision or key in ('01','12') else 'перенос',
                      singleton_fraction=s['singletons']/s['n'],dimension=s['m'] if s['final']!=s['initial'] else s['d']-1,
                      retained_ids=ids(s['final']),pooled_ids=ids(s['initial']^s['final']),challenger_ids=ids(s['challenge']))
        summaries.append(record)
        for label,file in [('Все варианты переноса','original_options'),('Группы всех массивов','groups'),
                           ('Метки всех УИК','labels'),('Повторы проверки','repeats')]:
            frame=pd.read_csv(folder/(file+'.csv')).assign(массив=tag)
            if file=='original_options':
                frame['retained_ids']=frame['mask'].map(ids)
                frame['pooled_ids']=frame['mask'].map(lambda k:ids(s['initial']^k))
                frame['effective_dimension']=frame.m.where(frame['mask']!=s['initial'],s['d']-1)
                frame['original_columns']=s['d']
            frames.setdefault(label,[]).append(frame)
        ch=pd.read_csv(folder/'original_options.csv');ch=ch[ch['mask']==s['challenge']].iloc[0]
        for cov,ari in [(0,0),(.005,.01),(.01,.02),(.02,.04)]:
            passed=(s['same']>.5 and s['ari_low']>=-ari-1e-12 and s['coverage_low']>=-cov-1e-12 and s['F_low']>=-cov-1e-12
                    and ch.coverage>=s['full_coverage']-cov-1e-12 and ch.F>=s['full_F']-cov-1e-12)
            guard.append(dict(dataset=tag,coverage_F_margin=cov,ARI_margin=ari,
                              original_challenger=s['challenge'],confirmed_challenger=passed,
                              resulting_mask=s['challenge'] if passed else s['initial']))
    df=pd.DataFrame(summaries)
    df.to_csv(results_root/'summary.csv',index=False,encoding='utf-8-sig')
    docs.extend(['Версия 3.1, 80 повторов на каждом массиве. Все 12 являются разработческими.' if revision else 'Первичный перенос версии 3.0, 20 повторов. Два разработческих и десять проверочных файлов.', '', '## Состав, детализация, качество','',
        'Покрытие и доли близких пар указаны для TV≤5 п. п., порог внутри группы 90%. Размерность полного профиля равна d−1, сокращённого — числу отдельно оставленных долей. F — доля близких среди всех внутригрупповых пар.',''])
    docs.append(rows_markdown(['Массив','Исх. / итог столбцов','«Остальные», номера','k','Размер мин. / мед. / макс.','Одиночек','Прошло групп','Покрытие, %','F, %','ARI, сред. [Q10 … Q90]','Полный профиль: k / покрытие / ARI','Секунды'],
        [(r.dataset,f'{r.d} / {r.columns}',r.pooled_ids or '—',r.k,f'{r.min_size} / {r.median_size:g} / {r.max_size}',
          r.singletons,r.good,frac(r.coverage),frac(r.F),f'{dec(r.ari)} [{dec(r.ari_q10)} … {dec(r.ari_q90)}]',
          f'{r.full_k} / {frac(r.full_coverage)}% / {dec(r.ari_full)}',round(r.seconds,1)) for r in df.itertuples()]))
    docs.extend(['## Устойчивость отбора, потери, сравнение кандидата с полным','',
        'Доля повторений относится к исходному предварительному кандидату при новом поиске по изменённым голосам. Жаккар — совпадение множеств сохранённых долей. Интервалы Δ рассчитаны для кандидата относительно полного профиля. Потери и соседства показаны для итогового решения.',''])
    docs.append(rows_markdown(['Массив','Номера до проверки','Повторено, %','Жаккар набора','Интервал ΔARI','Интервал Δпокрытия, п. п.','Средняя / Q95 / Q99 / макс. потери, п. п.','Ложных, %','Соседи ±0,1 п. п., %'],
        [(r.dataset,r.challenger_ids,frac(r.same),dec(r.candidate_jaccard),
          f'{dec(r.ari_low)} … {dec(r.ari_high)}',f'{frac(r.coverage_low)} … {frac(r.coverage_high)}',
          ' / '.join(map(frac,[r.mean,r.q95,r.q99,r.maximum])),frac(r.risk),frac(r.near_01)) for r in df.itertuples()]))
    (ROOT/('FINAL_TABLES.md' if revision else 'TRANSFER.md')).write_text('\n'.join(docs))
    gf=pd.DataFrame(guard);gf.to_csv(results_root/'margin_sensitivity.csv',index=False)
    all_frames={k:pd.concat(v,ignore_index=True) for k,v in frames.items()}
    all_frames['Все варианты переноса'].to_csv(results_root/'all_sizes.csv',index=False,encoding='utf-8-sig')
    for sheet, file in [('Этапы фильтра','gate_counts.csv'),('Составы в повторах','reselection_counts.csv'),
                        ('Определения однородности','homogeneity_weights.csv'),('Уровни для 12 массивов','scales.csv')]:
        all_frames[sheet]=pd.read_csv((results_root if file!='scales.csv' else ROOT)/file,dtype={'id':str})
    return {'Итоги 12 массивов':df,'Участники':pd.DataFrame(naming),'Допуски неухудшения':gf,**all_frames}


def figure():
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    for key,color in [('altai','#126374'),('rostov','#a34329')]:
        d=ROOT/'results'/key
        lv=pd.read_csv(d/'levels.csv').query("rule=='adaptive'")
        axes[0].plot(lv.level,lv.coverage*100,marker='o',color=color,label=PILOTS[key])
        stab=pd.read_csv(d/'intensity_summary.csv')
        zz=stab[(stab.scope=='all')&(stab.level=='optU')].sort_values('fraction')
        axes[1].plot(zz.fraction*100,zz['mean'],marker='o',color=color)
        axes[1].fill_between(zz.fraction*100,zz.q10,zz.q90,color=color,alpha=.16)
    axes[0].set(xlabel='Максимальное число групп',ylabel='Покрытие, %',ylim=(-3,104),title='Адаптивный срез, TV ≤ 5 п. п.')
    axes[1].set(xlabel='Сохранено голосов каждой УИК, %',ylabel='ARI исходного и повторного разбиений',ylim=(-.03,1.03),title='Глобальный срез по U, среднее и Q10–Q90')
    for ax in axes:ax.grid(alpha=.17)
    axes[0].legend(fontsize=8,loc='center right')
    fig.savefig(ROOT/'diagnostics.png',dpi=180);plt.close(fig)


def main():
    dev=make_dev(); previous=make_transfer();trans=make_transfer(revision=True)
    trans['Первичная проверка 3.0']=previous['Итоги 12 массивов']
    trans['Представители групп']=pd.read_csv(ROOT/'revision31'/'representatives.csv',dtype={'id':str})
    notes=pd.DataFrame({'Поле':['coverage','F / worst','ari, ari_q10, ari_q90','risk / recall','near_01','mean / q95 / q99 / maximum',
        'same / candidate_jaccard','loo_final_same','ari_low / coverage_low / F_low','scope / small_only','Участники и метки'],
        'Значение':['Доля всех УИК в группах размера ≥2 с ≥90% пар в TV≤0,05.','Общая попарная доля близких / худшая группа.',
        'Средний и эмпирические квантили ARI, 80 повторов для версии 3.1 и 20 для первичной проверки версии 3.0. Доля голосов 95%.','Ложные среди признанных близкими / сохранение исходно близких.',
        'Доля 10 выбранных соседей в исходной полосе радиус десятого соседа +0,001.',
        'TV в долях единицы. Для процентных пунктов умножить на 100.','Повторение предварительного состава / Жаккар к исходному составу.',
        'Совпадение итогового решения при исключении одного испытания из оценки допуска.',
        'Нижние односторонние 95%-ные границы средних парных разностей кандидат минус полный состав.',
        'Возмущались все / только нижний дециль УИК по числу действительных голосов, включая равенства.',
        'Номера участников начинаются с 1. Группы начинаются с 0, их метки локальны для своего массива и профиля.']})
    with pd.ExcelWriter(ROOT/'TABLES.xlsx',engine='xlsxwriter') as x:
        for tab,z in {'Справка':notes,**trans,**dev}.items():
            front=[c for c in ['массив','dataset','phase','d','columns','k','coverage','ari'] if c in z]
            z=z[front+[c for c in z if c not in front]]
            z.to_excel(x,sheet_name=tab,index=False)
            ws=x.sheets[tab];ws.freeze_panes(1,1);ws.autofilter(0,0,len(z),len(z.columns)-1)
            for j,c in enumerate(z.columns):
                ws.set_column(j,j,86 if c in ('Значение','участник','component') else 32 if c in ('массив','dataset','selected','file') else max(12,min(len(c)+2,25)))
    figure()


if __name__=='__main__': main()
