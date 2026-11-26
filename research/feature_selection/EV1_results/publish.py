"""Publish descriptive EV1 results after all preregistered runs have finished."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t

from intake import decode

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
RUN = ROOT / 'runs'
MODELS = ('hyper', 'multi')
MODES = ('fixed', 'adaptive')
ID = 14
REG = pd.read_csv(ROOT / 'registry.csv')
D = ROOT / 'tables'
D.mkdir(exist_ok=True)


def read(folder, token='14', root=RUN):
    return pd.read_csv(root / folder / f'{token}.csv', dtype={'s': str})


def write(name, rows):
    data = pd.DataFrame(rows)
    data.to_csv(D / (name + '.csv'), index=False, encoding='utf-8-sig')
    return data


def branches(s, names):
    blocks = [[n for i, n in enumerate(names) if mask & (1 << i)]
              for mask in map(int, str(s).split('.'))]
    return [' + '.join(b) for b in blocks]


def gate(mean, low, high, model):
    if model == 'hyper':
        return 'подтверждена' if low >= .5 else ('не подтверждена' if high < .5 else 'недостаточно данных')
    return 'подтверждена' if low > 0 else ('не подтверждена' if high <= 0 else 'недостаточно данных')


def interval(sample):
    values = np.asarray(sample, float)
    se = values.std(ddof=1) / np.sqrt(len(values))
    width = t.ppf(.975, len(values) - 1) * se
    return dict(R=len(values), mean=values.mean(), SE=se, low=values.mean()-width, high=values.mean()+width)


def source_names():
    inventory = pd.read_csv(BASE / 'inventory.csv')
    names = {}
    with ZipFile(BASE / 'source_csv.zip') as z:
        for i, row in inventory.iterrows():
            head = decode(z.read(row.source))[0]
            start = head.index('uik') + 13
            names[i+1] = head[start:start+row.parts]
    return names


def validation():
    settings = json.loads((BASE / 'validation_12/protocol.json').read_text())
    original = read('decisions').query("mode=='default'").iloc[0]
    primary = read('B_choices').set_index('mode')
    a0 = read('A').iloc[0]
    f = pd.read_csv(ROOT/'normalized/14.csv')
    names = [n.removeprefix('votes | ') for n in f.columns[2:]]
    d = len(names)
    labels = read('B_labels','14_adaptive')
    assert labels[['source_line','uik']].equals(f[['source_line','uik']])
    assert labels.uik.is_unique and labels.label.nunique() == primary.loc['adaptive','k']
    assert np.array_equal(labels.label, read('labels').full)
    assert np.array_equal(labels.label, read('B_labels','14_fixed').label)
    assert not primary.reduced.any()
    label_groups = read('groups').query('alg==@original.alg and k==@original.k').copy()
    assert len(label_groups)==original.k
    assert np.array_equal(label_groups.set_index('group').n.sort_index(), labels.label.value_counts().sort_index())
    assert len(labels)==1962 and labels.label.notna().all()
    groups = label_groups.drop(columns=['alg','k']).set_index('group')
    fixed = read('fixed_grid').query('alg==@original.alg and k==@original.k').copy()
    fixed_group = read('fixed_groups').query('alg==@original.alg and k==@original.k')
    obs_metrics, ari, recover, outcome, replay = [], [], [], {}, []
    for m in MODELS:
        peer, gj, choices, ar, outer, durations = [], [], [], [], [], []
        r_count = settings['external_replays_per_file_per_model']
        for j in range(r_count):
            token = f'14_{m}_{j:02}'
            a = read('A',token).iloc[0]
            b = read('B_choices',token).set_index('mode')
            record = read('outer',token).set_index('mode')
            tally = read('timing',token).iloc[0]
            peer.append(np.load(RUN/'B_peers'/f'{token}.npy'))
            gj.append(read('B_groups',token).sort_values('group').J.values)
            choices.append(b)
            ar.append(a)
            outer.append(record)
            durations.append(tally.seconds)
            replay.append(dict(model=m,rep=j,seed=8121000+14000+100000*(m=='multi')+j,
                               A=a.s,dim_A=a.dim,B_fixed=b.loc['fixed','s'],B=b.loc['adaptive','s'],
                               dim_B=b.loc['adaptive','dim'],alg=b.loc['adaptive','alg'],k=b.loc['adaptive','k'],
                               ARI=b.loc['adaptive','ari_procedure'],seconds=tally.seconds,
                               process_peak_KiB=tally.maxrss_KiB))
        for mode in ('fixed','k_only','algorithm_only','joint'):
            z=pd.DataFrame([r.loc[mode] for r in outer])
            ari.append(dict(model=m,procedure='full_profile_'+mode,
                            same_k=z.same_k.mean(),same_alg=z.same_alg.mean(),
                            same_structure=(z.same_k & z.same_alg).mean(),**interval(z.ari)))
        for mode in MODES:
            z=pd.DataFrame([r.loc[mode] for r in choices])
            sel=primary.loc[mode]
            entry = dict(model=m,procedure='B_'+mode,
                         same_k=(z.k==sel.k).mean(),same_alg=(z.alg==sel.alg).mean(),
                         same_structure=((z.k==sel.k) & (z.alg==sel.alg)).mean(),**interval(z.ari_procedure))
            entry['criterion'] = gate(entry['mean'],entry['low'],entry['high'],m)
            ari.append(entry)
            if mode=='adaptive':
                outcome[m]=entry
        for branch, ss, dims, orig_s, orig_dim in [
            ('A',[v.s for v in ar],[v.dim for v in ar],a0.s,a0.dim),
            *[(mo,[v.loc[mo,'s'] for v in choices],[v.loc[mo,'dim'] for v in choices],
                primary.loc[mo,'s'],primary.loc[mo,'dim']) for mo in MODES]]:
            for metric,values in [('точный состав',np.array(ss)==orig_s),
                                  ('есть сокращение',np.array(dims)<d-1),
                                  ('та же размерность',np.array(dims)==orig_dim)]:
                n=len(values)
                hit=int(sum(values))
                ci=binomtest(hit,n).proportion_ci(.95,method='exact')
                recover.append(dict(model=m,branch=branch,metric=metric,hits=hit,R=n,rate=hit/n,
                                    low=ci.low,high=ci.high,criterion=('подтверждена' if ci.low>=.8 else
                                    ('не подтверждена' if ci.high<.8 else 'недостаточно данных')) if metric=='точный состав' else ''))
        labels['J_'+m]=np.mean(peer,axis=0)
        labels['weak_'+m]=labels['J_'+m] < .50
        groups['J_'+m]=np.mean(gj,axis=0)
        groups['weak_UIK_'+m]=labels.groupby('label')['weak_'+m].mean()
        groups['J_fixed12_'+m]=fixed_group.query('model==@m').set_index('group').J
        rr=fixed.query('model==@m').iloc[0]
        obs_metrics.append(dict(model=m,weak_UIK=float(labels['weak_'+m].mean()),
                                weak_groups=(groups['J_'+m]<.5).mean(),peer=labels['J_'+m].mean(),
                                weak_UIK_fixed12=rr.weak,ARI_fixed12=rr.ari,SE_fixed12=rr.se,
                                R_fixed=12,R_outer=r_count))
    for level in (5,10,15,20):
        o=(groups.n*(groups.q<=level/100)).sum()/len(labels)
        c=(groups.n*(groups.upper<=level/100)).sum()/len(labels)
        assert np.isclose(o,original[f'obs{level}']) and np.isclose(c,original[f'c{level}'])
    candidate = read('B_candidates')
    candidate['состав']=[ ' | '.join(branches(s,names)) for s in candidate.s ]
    reason = 'Каждый номинант Б дал C10=0 при пороге 0,90. В банке А нет сертифицированного сокращения.'
    features=pd.DataFrame(dict(признак=names,сумма_голосов=f.iloc[:,2:].sum().values,
                               A='сохранён отдельно',Б='сохранён отдельно',основание=reason))
    return dict(original=original,names=names,labels=labels,groups=groups.reset_index(),fixed=fixed,
                primary=primary,a=a0,ari=write('ARI',ari),recover=write('repeatability',recover),
                weak=write('weak',obs_metrics),outcome=outcome,replay=write('replays',replay),
                candidate=write('candidates',candidate),features=write('features_14',features))


def common(dec):
    return {**{x:dec[x] for x in ['median','q90','q','big','bigq','bigupper','worst','md50','md95','sil']},
            **{key:dec[key] for lev in (5,10,15,20) for key in (f'obs{lev}',f'c{lev}')}}


def summary(v):
    hist=pd.read_csv(BASE/'v12/SUMMARY.csv')
    oldroot=BASE/'v12/results'
    names_by_id=source_names()
    rows=[]
    for _,r in hist.iterrows():
        i=int(r.file)
        code=f'{i:02}'
        names=names_by_id[i]
        dec=read('decisions',code,oldroot).query("mode=='default'").iloc[0]
        b=read('B_choices',code,oldroot).query("mode=='adaptive'").iloc[0]
        a=read('historical',code,BASE/'v11/results').query("kind=='A'").iloc[0]
        assert not b.reduced and a.dim==len(names)-1
        row=dict(ID=i,массив=r.region,выборка='историческая',статус='разработка',УИК=int(r.n),
                 признаков=len(names),размерность_исходная=len(names)-1,A_dim=a.dim,Б_dim=b.dim,
                 сохранено=len(names),агрегировано=0,исключено=0,
                 признаки=' | '.join(names),решение='А и оба режима Б вернули полный профиль',
                 алгоритм=b.alg,k=b.k,база_Q95=dec.q,изменение_Q95=b.q-dec.q,**common(dec),
                 доля_крупнейшей=dec.big/r.n,источник='v11/historical, external · v12/results, SUMMARY')
        for m in MODELS:
            choices=[pd.read_csv(path,dtype={'s':str}).query("mode=='adaptive'").iloc[0]
                     for path in sorted((oldroot/'B_choices').glob(f'{code}_{m}_*.csv'))]
            exta=[pd.read_csv(path).query("kind=='A'").iloc[0]
                  for path in sorted((BASE/'v11/results/external').glob(f'{code}-{m}-*.csv'))]
            fg=read('fixed_grid',code,oldroot).query('alg==@b.alg and k==@b.k and model==@m').iloc[0]
            row[f'ARI_Б_{m}']=np.mean([x.ari_procedure for x in choices])
            row[f'R_Б_{m}']=len(choices)
            row[f'состав_Б_{m}']=np.mean([x.s==b.s for x in choices])
            row[f'R_A_{m}']=len(exta)
            row[f'состав_A_{m}']=np.mean([x.same_set for x in exta])
            row[f'ARI_фикс_{m}']=fg.ari
            row[f'слабые_Б_{m}']=np.nan
            row[f'слабые_перевыбор_структуры_{m}']=r['weak_joint_'+m]
        row['примечание']='В архиве слабые УИК измерены при перевыборе структуры полного профиля. Сквозное время EV1 и слабые УИК после полного отбора Б для исторических файлов отсутствуют.'
        rows.append(row)
    for r in REG.itertuples():
        row=dict(ID=r.id,массив=r.file,выборка='внешняя поставка',статус=r.status,УИК=np.nan,
                 строк_территории=r.target,признаков=4 if 'президент' in r.file else 14,
                 источник='EV1, исходный CSV и журнал строк',примечание='Расчёт приостановлен. '+r.status)
        if r.id==ID:
            dec=v['original']; b=v['primary'].loc['adaptive']
            row.update(УИК=len(v['labels']),размерность_исходная=13,A_dim=v['a'].dim,Б_dim=b.dim,
                       сохранено=14,агрегировано=0,исключено=0,признаки=' | '.join(v['names']),
                       алгоритм=b.alg,k=b.k,база_Q95=dec.q,изменение_Q95=b.q-dec.q,
                       решение='У всех номинантов C10=0',**common(dec),доля_крупнейшей=dec.big/dec.n,
                       примечание='Технический эксперимент полный. Происхождение выгрузки подтверждено частично.',
                       время_задач_с=v['replay'].seconds.sum()+read('timing').iloc[0].seconds,
                       пик_процесса_МиБ=max(v['replay'].process_peak_KiB.max(),read('timing').iloc[0].maxrss_KiB)/1024)
            for m in MODELS:
                z=v['recover'].query("model==@m and metric=='точный состав'").set_index('branch')
                w=v['weak'].query('model==@m').iloc[0]
                row.update({f'ARI_Б_{m}':v['outcome'][m]['mean'],f'R_Б_{m}':32,
                            f'состав_Б_{m}':z.loc['adaptive','rate'],f'R_A_{m}':32,
                            f'состав_A_{m}':z.loc['A','rate'],f'ARI_фикс_{m}':w.ARI_fixed12,
                            f'слабые_Б_{m}':w.weak_UIK})
                peer=np.stack([np.load(p)['joint'] for p in sorted((RUN/'peers').glob(f'14_{m}_*.npz'))]).mean(0)
                row[f'слабые_перевыбор_структуры_{m}']=np.mean(peer<.5)
        rows.append(row)
    result=write('summary_20',rows)
    assert list(result.ID)==list(range(1,21)) and result['УИК'].notna().sum()==13
    return result


def finish(v, s):
    dec = v['original']
    full=read('B_choices')
    screened=read('B_screen')
    groups=write('groups_14',v['groups'])
    labels=write('labels_14',v['labels'])
    fixed = v['fixed']
    levels=write('coverage',[
        dict(TV=lev,УИК_O=int(groups.loc[groups.q<=lev/100,'n'].sum()),O=dec[f'obs{lev}'],
             УИК_C=int(groups.loc[groups.upper<=lev/100,'n'].sum()),C=dec[f'c{lev}'],N=len(labels))
        for lev in (5,10,15,20)])
    hypotheses=write('hypotheses',[
        ('Техническая работоспособность, №14','подтверждена','Каждой из 1 962 УИК присвоена одна из 50 меток, 64 полных повтора, по 12 фиксированных подгонок на модель и конфигурацию.'),
        ('Сертифицированная геометрическая избыточность, №14','не подтверждена','А вернул полный профиль, все 14 позиций сохранены. Чувствительность поиска без известной истины неизвестна.'),
        ('Допустимость сокращения для кластеризации, №14','не подтверждена','Ни один из 4 номинантов в двух режимах Б не удовлетворил абсолютному C10.'),
        ('Однородность по основному порогу, №14','не подтверждена','C10=0 при требовании 0,90. Даже C20 меньше 0,90.'),
        ('Устойчивость разметки по ARI после полного перевыбора, №14','подтверждена','Нижние границы для H и M превышают заданные пороги 0,50 и 0 соответственно.'),
        ('Воспроизводимость состава признаков, №14','подтверждена','А, фиксированный Б и адаптивный Б возвращают полный профиль в 32/32 повторах каждой модели.'),
        ('Строгий содержательный успех на всех восьми переданных CSV','не подтверждена','Есть прямое нарушение основного требования у технически оценённого файла №14.'),
        ('Технический и научный перенос на восемь независимых кампаний','недостаточно данных','Полный расчёт возможен для 1/8 файлов, семь блокирует аудит. Происхождение участковых данных ни одного файла полностью не подтверждено.'),
        ('Чувствительность к истинно избыточным признакам и существование реальных электоральных типов','недостаточно данных','В региональных протоколах отсутствует эталонная разметка и истинный состав избыточных признаков.')])
    hypotheses.columns=['гипотеза','исход','основание']
    write('hypotheses',hypotheses)
    environment = dict(python=sys.version,os=platform.platform(),libraries={n:importlib.metadata.version(n)
                      for n in (line.split('==')[0] for line in (BASE/'v12/requirements.txt').read_text().splitlines())},
                      process_pool_workers=2,model_threads=1,original_seconds=read('timing').iloc[0].seconds,
                      sum_task_seconds=s.loc[s.ID==14,'время_задач_с'].item(),
                      maximum_individual_process_peak_MiB=s.loc[s.ID==14,'пик_процесса_МиБ'].item())
    (ROOT/'environment.json').write_text(json.dumps(environment,ensure_ascii=False,indent=2)+'\n')
    glossary=pd.DataFrame([
        ('Выборка','ID 1–12 — исторические кампании разработки, 13–20 — текущая поставка. Пустое поле результата означает отсутствие оценки.'),
        ('Единицы','В числовых листах TV, охват и доля приведены от 0 до 1. В листе «Охват» столбец TV — порог в процентных пунктах.'),
        ('Размерность','Замкнутый профиль из 14 исходных голосовых категорий имеет 13 независимых координат.'),
        ('A / fixed / adaptive','Геометрический отбор / Б с фиксированной относительно базы структурой / Б с повторным выбором структуры; основной результат — adaptive.'),
        ('Метки','source_line — физическая строка исходного CSV с учётом заголовка, label — основная метка, uik — идентификатор поставщика.'),
        ('hierarchy и medoids','Среднее связывание с назначением ближайшему медоиду и архивный алгоритм K-медоидов.'),
        ('median, q90, q','Медиана, Q90, Q95 полных невзвешенных TV между парами одной группы.'),
        ('obs5…obs20, c5…c20','Доля УИК в группах, где наблюдаемый Q95 / его верхняя блочная оценка укладывается в порог.'),
        ('big, bigq, bigupper, worst','Число УИК в крупнейшей группе, её Q95 и верхняя граница, максимальный измеримый групповой Q95.'),
        ('md50, md95, sil','Медиана и Q95 полного TV до медоида, средний силуэт.'),
        ('hyper (H), multi (M)','Гипергеометрическое прореживание и мультиномиальное перераспределение, обе модели при доле 0,95.'),
        ('ARI_Б','Средний ARI относительно основных меток при полном повторе выбора признаков и структуры. R — фактически доступные повторы соответствующей процедуры.'),
        ('ARI_фикс','Отдельная серия по 12 подгонок каждой модели при исходном алгоритме и k.'),
        ('same_structure','Доля повторов, в которых одновременно совпали алгоритм и число кластеров.'),
        ('J, weak','Жаккар с поправкой на случай по 32 перестановкам. Слабая УИК — среднее J ниже 0,50. Групповая J сравнивает группу с наиболее похожей новой группой.'),
        ('s','Точки разделяют блоки. Целая маска блока указывает позиции исходных категорий (младший бит — первая). В листе «Кандидаты» есть расшифровка.'),
        ('NI, harm, uncertain','Относительное неухудшение, свидетельство ухудшения или неопределённый исход парных проверок.'),
        ('Основание пустых ячеек','Для внешних файлов указано в статусе. Исходное число признаков президентских CSV — число заявленных кандидатов. Для исторических слабых назначений полный Б и время EV1 не записывались.'),
        ('Ограничения','Условные интервалы по модельным повторам не учитывают ошибки выгрузки. Отрицательный C10 не препятствует выдаче операционных меток.'),
    ],columns=['поле','пояснение'])
    sheets = {'Сводка 20':s, 'Исходы':hypotheses,'Приём 8':REG, 'Охват':levels,
              'Признаки':v['features'], 'Основное решение':pd.DataFrame([dec]),
              'Профиль и Б':full, 'Сертификат А':read('A'),'Кандидаты':v['candidate'],
              'ARI':v['ari'],'Устойчивость состава':v['recover'], 'Слабые УИК':v['weak'],
              'Группы':groups,'Метки УИК':labels,'Повторы':v['replay'],'Фиксированные 12':fixed,
              'Сетка':read('grid'),'Пересечения':pd.read_csv(ROOT/'cross_file.csv'),
              'Аудит строк':pd.read_csv(ROOT/'row_audit.csv'), 'Словарь':glossary}
    with pd.ExcelWriter(ROOT/'EV1.xlsx', engine='xlsxwriter',
                        engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as out:
        workbook=out.book
        head=workbook.add_format({'bold':True,'font_color':'white','bg_color':'#164B58','valign':'vcenter'})
        num=workbook.add_format({'num_format':'0.0000'})
        for name,df in sheets.items():
            df.to_excel(out,sheet_name=name,index=False)
            sheet=out.sheets[name]
            sheet.freeze_panes(1, 2 if name=='Сводка 20' else 1)
            sheet.autofilter(0,0,len(df),len(df.columns)-1)
            sheet.set_row(0,28)
            for j,col in enumerate(df.columns):
                width=max(len(str(col))+3, df[col].astype(str).str.len().quantile(.9)+2)
                sheet.set_column(j,j,min(85,max(10,width)),num if pd.api.types.is_float_dtype(df[col]) else None)
                sheet.write(0,j,col,head)
    hypotheses_text='\n'.join(f'|{r[0]}|{r[1]}|{r[2]}|' for r in hypotheses.itertuples(index=False,name=None))
    coverage='\n'.join(f'|{r.TV}|{r.УИК_O}|{100*r.O:.2f}%|{r.УИК_C}|{100*r.C:.2f}%|' for r in levels.itertuples())
    stability='\n'.join(f"|{m}|{v['outcome'][m]['mean']:.3f}|{v['outcome'][m]['SE']:.3f}|{v['outcome'][m]['low']:.3f}–{v['outcome'][m]['high']:.3f}|{100*v['outcome'][m]['same_structure']:.1f}%|{100*v['weak'].set_index('model').loc[m,'weak_UIK']:.1f}%|" for m in MODELS)
    report=f'''# Внешняя исследовательская проверка 12.0-D-EV1

**Из восьми полученных файлов один прошёл технический расчёт.** Это выборы Госдумы в Иркутской области, 1 962 УИК. Основной порог однородности не достигнут. Оставшиеся семь файлов остановлены при входном аудите. Независимая проверка восьми кампаний остаётся открытой. Сводка всех 20 массивов, включая семь строк без оценок, находится в [Excel](EV1.xlsx) и [CSV](tables/summary_20.csv).

## Приём и независимость

Предрегистрация — `81cd7e6fe1653b2850e542b41699b996cdca062e`, ядро — `f8c49f46df01e42b2b5c79ba5a79a44839247cc8`. Проверены SHA-256 архива, протокола и 3 371 архивного файла. Исторические массивы использовались для разработки и не входят в знаменатель внешней проверки.

В четырёх CSV обнаружены 4 748 вхождений строк исторических регионов. У четырёх президентских CSV заголовок расходится с порядком колонок. Эти множества пересекаются. Для №13 отсутствуют счётчики 19 УИК. В №20 имеется запись о ДЭГ без номера УИК. По файлу №14 согласованы балансы каждой УИК, сверены три итоговых показателя во всех четырёх округах с опубликованными результатами 2021 года. Дата, способ выгрузки и участковая цепочка происхождения остаются неподтверждёнными. Основания решения по каждому файлу, диапазоны строк и источник сверки приведены в [акте приёма](INTAKE.md).

## Иркутская область, Госдума

Все 1 962 допустимые УИК получили ровно одну основную метку. Проверено 22 конфигурации на сетке зафиксированной версии. Правило по умолчанию выбрало ветвь компромисса, иерархический алгоритм и **50 групп**. Совпали основные метки адаптивного Б, метки фиксированного Б и полной базы.

А сохранил все 14 партий. Размерность замкнутого профиля равна 13. Для выбранного полного профиля максимальная потеря TV, Q99 потери и проверочная ошибка реконструкции равны нулю по построению. Сертификата для меньшего числа координат поиск не дал. В Б рассмотрен банк из 48 представлений, 4 номинанта проверены в обоих режимах. У всех восьми проверенных сочетаний C10 равен нулю при требовании 0,90. В фиксированном Б парный тест устойчивости дал два результата с доказанным ухудшением и два неопределённых, в адаптивном Б — три ухудшения и один неопределённый результат. Исключённых и объединённых категорий нет. Каждая партия перечислена на листе «Признаки», составы проверенных альтернатив и основания отказа — на листе «Кандидаты». Изменения итоговых Q95 и C10 относительно полной базы равны нулю.

Медиана полного TV между парами внутри групп — **11,68 п. п.**, Q90 — **17,03**, Q95 — **18,65**. В крупнейшей группе 951 УИК (48,47%), её Q95 — 18,24 п. п., верхняя блочная оценка — 19,05. Максимальный измеримый групповой Q95 — 25,60 п. п. Медиана и Q95 расстояния до медоида — 9,53 и 15,07 п. п. Средний силуэт — 0,103. Из 50 групп 15 состоят из одной УИК и 27 содержат меньше пяти УИК.

|Порог TV, п. п.|УИК по наблюдаемому Q95|Наблюдаемый охват O|УИК по верхней границе Q95|Подтверждённый охват C|
|---:|---:|---:|---:|---:|
{coverage}

В знаменателе каждого охвата 1 962 УИК. Неопределённые границы не дают положительного охвата. При основном пороге 10 п. п. охват равен нулю даже по наблюдаемому Q95. Уровень 20 п. п. позволяет подтвердить однородность крупнейшей группы, но всё ещё не достигает требуемых 90% УИК.

## Полный повтор выбора

|Модель|Средний ARI|SE|95%-й интервал|Повторены исходные алгоритм и k|Слабые назначения УИК|
|---|---:|---:|---:|---:|---:|
{stability}

H (hyper) — гипергеометрическое прореживание, M (multi) — мультиномиальный сценарий. Для каждой модели получены все 32 полных повтора А, Б и выбора структуры. Иерархический алгоритм и 50 групп в точности повторились в 14/32 реализаций H и 5/32 реализаций M. Отдельная серия из 12 подгонок при фиксированных параметрах дала ARI 0,657 и 0,556 соответственно. В обоих сценариях нижняя граница ARI полного выбора проходит предписанный сценарный порог. Тем не менее средний скорректированный Жаккар ниже 0,50 у 54% групп в H и 80% в M. Групповые оценки, слабые назначения каждой УИК и раздельный вклад перевыбора алгоритма и k приведены в книге.

А и оба режима Б вернули тот же полный набор в 32/32 реализаций каждой модели. Точный 95%-й интервал частоты совпадения — 89,1–100%. Частота любого сокращения — 0/32 с интервалом 0–10,9%. Совпадение полного состава показывает воспроизводимость возврата к базе. Данных о чувствительности к действительно избыточным признакам этот исход не даёт.

## Гипотезы

|Гипотеза и область вывода|Исход|Основание|
|---|---|---|
{hypotheses_text}

Из четырёх думских файлов технически оценён один, абсолютный C10 выполнен в 0/1 оценимых. Из четырёх президентских файлов оценимых нет. На восемь поставленных файлов получено 0 подтверждённых независимых успехов. Остальные семь не имеют численного исхода. Интервалы описывают вариативность модельных повторов условно по одному файлу. Они не распространяются на новые кампании или ошибки источника.

## Вычисления и воспроизведение

Сумма длительностей исходного расчёта и 64 внешних задач — {environment['sum_task_seconds']:.1f} с, исходный расчёт — {environment['original_seconds']:.1f} с. Во внешнем цикле использованы два рабочих процесса, по одному потоку линейной алгебры. Максимальный зарегистрированный RSS отдельного процесса — {environment['maximum_individual_process_peak_MiB']:.1f} МиБ. Длительности параллельных задач складываются и превышают календарное время. В полном плане восьми файлов завершены 64 из 512 внешних реализаций. Платформа и версии библиотек находятся в environment.json.

При повторном запуске из каталога EV1_results в репозитории установить зависимости v12/requirements.txt под Python 3.12, задать OPENBLAS_NUM_THREADS=1 и OMP_NUM_THREADS=1. Сверить архив командой `python ../validation_12/verify_freeze.py <путь_к_Project_cluster_structure_12.zip>`, затем запустить `python intake.py`, `python evaluate_ev1.py 14` и `python publish.py`. Для полностью нового прогона использовать отдельную копию каталога без runs. Каждая реализация имеет заранее заданное семя. В архиве сохранены все восемь оригиналов, нормализованный файл №14 и контрольные суммы. В книге приведены результаты отдельных повторов, решения по маскам и основные метки.

Отчёт описывает первую поставку. Следующая точка продолжения — документированные исходные данные по семи остановленным файлам и сведения о происхождении восьми выгрузок. Зафиксированный алгоритм 12.0-D не изменялся.
'''
    (ROOT/'REPORT.md').write_text(report,encoding='utf-8')


if __name__=='__main__':
    results=validation()
    finish(results, summary(results))
