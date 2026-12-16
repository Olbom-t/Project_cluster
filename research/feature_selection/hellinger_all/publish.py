"""Publish tables from saved results only. Distances in Excel are percentage points."""
from pathlib import Path
import pandas as pd, numpy as np,xlsxwriter
R=Path(__file__).resolve().parent/'results'
def read(file):
    return pd.read_csv(R/(file+'.csv'),dtype={'mask':str})
s=read('summary')
g=read('groups')
t=read('trials')
a=read('aggregates')
c=read('contrasts')
z=read('frequencies')
assert len(s)==120 and len(g)==s.k.sum() and len(t)==960
assert np.allclose(g.groupby(['id','v']).n.sum(),s.n)
assert np.allclose(g.filter(regex='^p[0-9]').sum(axis=1),1)
assert (s.query('v==4')['mask'].values==s.query('v==5')['mask'].values).all()
assert t.groupby(['id','model','rep']).size().eq(5).all()
labels={}
def names(cols,values):
    keys=cols.split();values=values.split('|')
    assert len(keys)==len(values)
    labels.update(zip(keys,values))
names('id region type subset v mode n r0 r shrink alg blocks omit mask k sizes q worst bigq sil unjustified margin c10 c15 c20 minimum maximum single',
'ID|Регион|Выборы|Набор|№|Вариант|УИК|r исход.|r итог|Сокращение|Алгоритм|Блоки исходных позиций|Пропущены|Код состава|Групп k|Размеры по порядку групп|Q95, п. п.|Худший Q95, п. п.|Q95 крупнейшей, п. п.|Силуэт|Запас ≤ 0 или одиночка|Запас P50, п. п.|C10|C15|C20|Мин. размер|Макс. размер|Одиночки')
names('reliable harm harm_share hard peak concentration isolates P1','Надёжные|УИК с ущербом|Доля с ущербом|Рост > 5 п. п., УИК|Пик ущерба, п. п.|Макс. доля в группе|Изоляты с ущербом|P1 пройдена')
for m in 'HM':
    for k,f in zip(['ari','J','same','same_k','dim','k','one'],['ARI','J*','Состав совпал','k совпало','Среднее r','Среднее k','Один лист, раз']):
        labels[k+m]=f+' '+m
names('group position name mean model rep seed dim same same_k ari J','Группа|Позиция|Название в бюллетене|Средняя доля|Модель|Повтор с 0|Семя|Размерность|Состав совпал|k совпало|ARI|J*')
names('metric N avg median low high worstvalue worstid','Показатель|Число массивов|Среднее|Медиана|Минимум|Максимум|Худшее|ID худших')
names('red comparable valid short8 signal repeat_signal shape shape_hm NI threshold success verdict','Сокращён|Оба k ≥ 2|Оба k 2–80 во всех повторах|Сокращение 8/8|Сигнал ширины|Сигнал и в H, M|Допуски качества|Допуски H, M|Допуски ARI и J*|Пороги ARI|Комплексный успех|Вывод')
names('reduced tested less_q less_w both higher_sil less_k less_U nonnegative reduced8','Сокращено|Сравнимых сокращений|Q95 ниже|Худший ниже|Оба ниже|Силуэт выше|k меньше|U ниже|ARI и J* без снижения|Сокращение 8/8')
for j in range(1,15):labels['p'+str(j)]='Доля '+str(j)
for col in c:
    if col.startswith('d_'):labels[col]='Δ '+labels[col[2:]]
pct=set('shrink c10 c15 c20 unjustified reliable harm_share concentration sameH sameM same_kH same_kM mean'.split())|{'p'+str(j) for j in range(1,15)}
points=set('q worst bigq margin peak'.split())
dec=set('sil ariH ariM JH JM ari J dimH dimM kH kM'.split())
wb=xlsxwriter.Workbook(str(R/'Hellinger_all.xlsx'),{'strings_to_urls':False})
navy='#163B53';teal='#007B71'
def style(**p):return wb.add_format(dict(font_name='Calibri',font_size=10,valign='vcenter')|p)
head=style(bg_color=teal,font_color='white',bold=True,text_wrap=True)
title=style(bg_color=navy,font_color='white',bold=True,font_size=15,indent=1)
sub=style(bg_color='#E2F3F0',font_color=navy,indent=1)
fmt={(kind,b):style(bg_color=('#F0F5F9' if b else '#FFFFFF'),font_color=('#00655F' if kind=='%' else navy),
                    num_format={'%':'0.00%','d':'0.000','p':'0.00','n':'General'}[kind]) for kind in ['%','d','p','n'] for b in [0,1]}
w=wb.add_worksheet('Итог');w.hide_gridlines(2);w.set_column(0,0,24);w.set_column(1,1,108)
w.merge_range('A1:B1','Хеллингер × a18d560b    /    24 кампании   •   42 436 УИК',title);w.set_row(0,36)
desc=style(font_size=11,text_wrap=True,font_color=navy,indent=1,bg_color='#F0F5F9')
link=style(font_size=11,bold=True,underline=1,font_color=teal,indent=1)
for i,(name,txt) in enumerate([
('Сравнение','120 строк. № 1 и 2 — 12.0-D с полным и выбранным составом при фиксированных алгоритме и k. № 3 — полное дерево. № 4 закрепляет состав. № 5 заново выбирает его в каждом повторе.'),
('Частоты','Дума. Фиксация сохраняет ARI и J* в допуске на 12 из 12 массивов. Переотбор — на 7 из 12. Лишь на одном массиве снизились оба Q95, там нарушена защита P1.'),
('Сводка','Президент. В 10 из 12 случаев дерево дало один лист. Средние ARI, J*, силуэт и запасы для дерева рассчитаны только на двух массивах. В целом комплексного успеха нет.'),
('Эффекты','Разности относительно полного варианта того же ядра. Сигнал ширины и защита P1 проверяются раздельно. Категории описывают результаты и не влияют на отбор.'),
('Признаки','Вертикальная черта разделяет блоки, плюс объединяет позиции. Пропущенные позиции в варианте 2 не входят в расстояние. Для дерева остаток образует явный блок.'),
('Позиции','Имена исходных позиций для каждого ID. Независимая размерность полного профиля равна числу позиций минус один.'),
('Группы','Профили — средние исходные доли при равном весе УИК. C10, C15, C20 здесь показывают прохождение группой каждого порога с поправкой на неопределённость.'),
('Повторы','Четыре общих входа H и четыре M на массив. У вариантов 1–4 состав фиксирован по протоколу. Только у № 5 совпадение состава оценивает воспроизводимость отбора.'),
('Локальные потери','P1 сравнивает каждую УИК с полным вариантом своего ядра. Надёжность требует защищённого C10, положительного запаса и среднего J* ≥ 0,50 отдельно в H и M.'),
('Масштаб','Все расстояния в книге даны в процентных пунктах TV. Доли показаны в процентах. NA означает неприменимость или отсутствие оценки. У одиночек запас не определён.'),
('Решение','Не заменять контрольную методику. Закреплённое дерево можно использовать для описания крупных думских групп с явным указанием их ширины. Подробности и критерии в README.md.')],2):
    w.set_row(i,43)
    if i<11:w.write_url(i,0,"internal:'"+name+"'!A1",link,name)
    else:w.write(i,0,name,head)
    w.write(i,1,txt,desc)
def sheet(name,data,note,freeze=2):
    sh=wb.add_worksheet(name);sh.hide_gridlines(2);sh.set_zoom(85);sh.set_tab_color(teal)
    sh.set_row(0,29);sh.set_row(1,22);sh.set_row(2,44)
    sh.merge_range(0,0,0,min(8,len(data.columns)-1),name+'    /    '+str(len(data))+' строк',title)
    sh.merge_range(1,0,1,min(11,len(data.columns)-1),note,sub)
    sh.freeze_panes(3,freeze);sh.autofilter(2,0,len(data)+2,len(data.columns)-1)
    sh.set_landscape();sh.repeat_rows(0,2);sh.fit_to_pages(1,0)
    for j,key in enumerate(data):
        width={'id':7,'v':6,'region':24,'type':15,'mode':17,'subset':21,'name':106,'mask':48,'blocks':68,'sizes':68,'worstid':37,'metric':29,'verdict':28,'seed':16,'omit':24}.get(key, max(12,min(20,len(labels[key])*.72+4)))
        sh.set_column(j,j,width);sh.write(2,j,labels[key],head)
    for i,rec in enumerate(data.itertuples(index=False,name=None),3):
        for j,(key,value) in enumerate(zip(data.columns,rec)):
            var=key.removeprefix('d_')
            avg=key in ('low','high','avg','median','worstvalue')
            if avg:var=rec[3]
            if key=='metric':value=labels[value]
            kind='%' if var in pct else 'p' if var in points else 'd' if var in dec or avg else 'n'
            if key=='signal' or key=='repeat_signal':
                if isinstance(value,str):value=value.replace('worst','худш. Q95').replace('q','Q95').replace('c10','C10')
            if pd.isna(value):value='NA';kind='n'
            elif kind=='p':value*=100
            sh.write(i,j,value,fmt[kind,i%2])
    return sh
def subset(cols):return s[cols.split()]
sheet('Сравнение',subset('id region type v mode n r0 r shrink k q worst c10 c15 c20 sil margin unjustified ariH ariM JH JM reliable harm_share P1 sameH sameM same_kH same_kM bigq minimum maximum single alg subset sizes dimH dimM kH kM oneH oneM'),'Исходные метрики и внешняя устойчивость. Для одного листа показатели разделимости и устойчивости не определены.',4)
sheet('Частоты',z,'Количество массивов. Частоты изменений приведены среди сопоставимых сокращений относительно полного варианта того же ядра.')
sheet('Сводка',a,'Равный вес кампаний. При отсутствии оценок N уменьшается. Без однозначного направления предпочтения худшее значение не задаётся.',4)
sheet('Эффекты',c,'Δ = вариант минус полный профиль своего ядра. Единица в столбце проверки означает выполнение условия.',4)
sheet('Признаки',subset('id region type v mode r0 r shrink blocks omit mask'),'Состав на исходных голосах. Нумерацию позиций см. на листе «Позиции».',4)
sheet('Позиции',read('names'),'Исходные названия в порядке входного файла и невзвешенное среднее долей по УИК.')
sheet('Группы',g,'ID, вариант и группа образуют ключ. Позиции 5–14 неприменимы к президентским данным.',3)
sheet('Повторы',t,'Общие внешние входы. Номер повтора внутри модели от 0 до 3. Состав записан через битовые маски блоков.',4)
sheet('Локальные потери',subset('id region type v mode n harm harm_share hard peak concentration isolates P1 reliable'),'Полные профили 1 и 3 служат базами сравнения с нулевым ущербом. Индивидуальные записи находятся в uik.csv.gz.',4)
wb.close()
