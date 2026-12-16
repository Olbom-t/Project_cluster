from measure import R,party
import pandas as pd,numpy as np,xlsxwriter
def read(n):return pd.read_csv(R/(n+'.csv'))
s=read('campaigns');g=read('groups');p=read('neighbors');e=read('effects');f=read('parties')
a,b,c,d=[s.query('v==@v').set_index('id') for v in (4,0,1,2)]
def summary():
    z=a['region n k pair_q95 r_mean r_q95 m_mean c5 c10 c15 c20 pair10 explained'.split()].copy()
    for col in ['r_mean','pair_q95','c10','explained','other']:
        z['d_'+col]=a[col]-b[col]
    z['minchanges']=g.groupby('id').minchanges.sum()
    return z.reset_index()
def workbook():
    w=xlsxwriter.Workbook(str(R/'Width.xlsx'),{'strings_to_urls':False})
    L={}
    def names(cols,values):
        vals=values.split('|')
        assert len(cols.split())==len(vals),(cols,values)
        L.update(zip(cols.split(),vals))
    names('id g g2 v region n n2 k weight minimum maximum single ties','ID|Группа|Группа Б|Разметка|Территория|УИК|УИК Б|Групп|Вес группы|Мин. n|Макс. n|Одиночки|Связки на границе')
    names('pair_mean pair_p50 pair_q95 worst pair10 pair15 pair20 over10 total within explained extra er_abs other excess closer',
          'Пары, среднее|Пары, P50|Пары, Q95|Худший Q95|Пар ≤ 10|Пар ≤ 15|Пар ≤ 20|Пар > 10|Все пары, среднее|Внутри W|Объяснено TV|Объяснено без вклада ЕР|Ошибка ЕР, MAE|½ MAE прочих, сумма|TV сверх ошибки ЕР|Чужой центр не дальше')
    for pr,name in [('r_','Средний'),('m_','Медоид')]:
        names(' '.join(pr+key for key in ['mean','median','q90','q95','max']),'|'.join(name+' • '+suffix for suffix in ['MAE','P50','Q90','Q95','макс.']))
    for t in (5,10,15,20):
        L['c'+str(t)]='Средний ≤ '+str(t);L['mc'+str(t)]='Медоид ≤ '+str(t)
    names('loo_mean loo10 er line uik ratio between pc1 pc2 positive1 negative1 residual top fraction er_share er_kprf tail core95 minchanges',
          'Без себя, MAE|Без себя ≤ 10|Среднее ЕР|Строка медоида|Медоид, УИК|Пары / массив|Вклад в R² TV|ПК1, дисперсия|ПК2, дисперсия|ПК1 максимум|ПК1 минимум|Остаток L1 / исходное|Лидер TV|Доля вклада|Вклад ЕР|ЕР + КПРФ|Удалено в диагностике|Q95 без хвоста|Мин. замен ≥')
    names('nearest distance central error order8 c10protected rel matchedH matchedM overlapH overlapM driftH driftM',
          'Сосед|TV центров|Зазор P05−P95|Баланс. ошибка|Порядок из 8|Прошла C10|Надёжные|Найдено H из 4|Найдено M из 4|Жаккар H|Жаккар M|Сдвиг H|Сдвиг M')
    names('pos party mean medoid low p05 p50 p95 high part load1 load2 mae',
          'Позиция|Партия|Средняя доля|Доля у медоида|Мин.|P05|P50|P95|Макс.|Вклад в TV пары|Нагрузка ПК1|Нагрузка ПК2|MAE доли')
    names('adj delta_er rise risepp fall fallpp positive a05 a95 b05 b95 sep equal_er clash match8 orderH orderM worst_gap',
          'Соседи|Δ ЕР, А−Б|Макс. плюс|Разность +|Макс. минус|Разность −|Партии с долей А > Б|А P05|А P95|Б P05|Б P95|Зазор мин−макс|Ошибка по ЕР|Другой не дальше, баланс|Обе найдены из 8|Порядок H из 4|Порядок M из 4|Мин. Δ при сопоставлении')
    L['case']='Ближайшая пара';L['axis']='ПК1 и остальные';L['tailcase']='Медиана и Q95 пар'
    for k0 in ['r_mean','pair_q95','c10','explained','other']:L['d_'+k0]='Δ '+L[k0]
    teal='#086C67';blue='#153955'
    def fmt(**p):return w.add_format(dict(font_name='Calibri',font_size=10,valign='vcenter')|p)
    hdr=fmt(bg_color=teal,font_color='white',bold=True,text_wrap=True,align='center')
    title=fmt(bg_color=blue,font_color='white',bold=True,font_size=15,indent=1)
    sub=fmt(bg_color='#DDF1EA',font_color=blue,indent=1)
    styles={(j,k0):fmt(bg_color=['#FFFFFF','#EFF4F7'][j],font_color=teal if k0=='%' else blue,num_format=v)
            for k0,v in {'%':'0.00%','r':'0.00','a':'0.000','i':'General'}.items() for j in [0,1]}
    sheet=w.add_worksheet('Навигация');sheet.hide_gridlines(2);sheet.set_column(0,0,26);sheet.set_column(1,1,105)
    sheet.merge_range('A1:B1','Представительность думских групп   /   12 массивов, 62 группы, 22 182 УИК',title);sheet.set_row(0,35)
    sheet.merge_range('A2:B2','Полный TV в п. п.   •   Доли и охваты в процентах   •   NA — оценка не определена   •   Откройте лист по ссылке',sub)
    link=fmt(bold=True,underline=1,font_color=teal,indent=1)
    body=fmt(text_wrap=True,bg_color='#EDF4F7',font_color=blue,indent=1,font_size=11)
    pct=set('weight pair10 pair15 pair20 over10 explained extra closer c5 c10 c15 c20 mc5 mc10 mc15 mc20 loo10 ratio between pc1 pc2 residual fraction er_share er_kprf error rel overlapH overlapM equal_er clash'.split())
    ints=set('id g g2 n n2 k minimum maximum single ties line pos tail minchanges nearest order8 c10protected matchedH matchedM adj match8 orderH orderM'.split())
    def table(name,desc,data,freeze=2,subtitle=None):
        row=len(w.worksheets())+1
        sheet.write_url(row,0,"internal:'"+name+"'!A1",link,name);sheet.write(row,1,desc,body);sheet.set_row(row,41)
        sh=w.add_worksheet(name);sh.set_zoom(85);sh.hide_gridlines(2);sh.set_tab_color(teal)
        sh.set_row(0,30);sh.set_row(1,25);sh.set_row(2,46)
        sh.merge_range(0,0,0,min(8,len(data.columns)-1),name+'   /   '+str(len(data))+' строк',title)
        sh.merge_range(1,0,1,min(11,len(data.columns)-1),subtitle or 'Все расстояния и доли партий в п. п.   •   Охваты и доли изменчивости в процентах. Определения на листе «Навигация».',sub)
        sh.freeze_panes(3,freeze);sh.autofilter(2,0,len(data)+2,len(data.columns)-1)
        sh.set_landscape();sh.repeat_rows(0,2);sh.fit_to_pages(1,0)
        for j,key in enumerate(data):
            width={'region':25,'v':23,'id':7,'case':35,'axis':22,'tailcase':29,'positive':78,'uik':20,'party':18}.get(key, max(10,min(20,len(L[key])*.7+3)))
            sh.set_column(j,j,width);sh.write(2,j,L[key],hdr)
        for i,rec in enumerate(data.itertuples(index=False,name=None),3):
            for j,(key,value) in enumerate(zip(data.columns,rec)):
                k0=key.removeprefix('d_')
                typ='%' if k0 in pct else 'a' if k0.startswith('load') else 'i' if k0 in ints or isinstance(value,str) else 'r'
                if pd.isna(value):value='NA';typ='i'
                sh.write(i,j,value,styles[i%2,typ])
    table('По массивам','Дерево с закреплёнными блоками. Δ — разность с контролем по ЕР. Минус у ошибки и плюс у охвата указывают на выигрыш дерева.',summary(),subtitle='Δ = дерево минус сортировка по ЕР с теми же размерами. Последняя колонка — нижняя граница при фиксированных размерах.')
    order={0:'ЕР по рангу',1:'12.0-D',2:'12.0-D + a18',4:'Дерево + a18'}
    table('Четыре разметки','Средний и медоид для каждой разметки. Покрытия рассчитаны по всем УИК. Без себя — среднее остальных УИК группы при прежней разметке. Одиночки не засчитываются в охват без себя.',s.drop(columns='own').assign(v=s.v.map(order)),3)
    table('Профили','Радиусы относительно среднего и медоида, ошибки и охват. Строка медоида — source_line в файле массива. Запись C10 относится к старому защищённому критерию пар, не к радиусу.',g['id g n weight er pair_q95 r_mean r_median r_q90 r_q95 r_max c5 c10 c15 c20 loo10 line uik m_mean m_median m_q90 m_q95 m_max mc5 mc10 mc15 mc20 c10protected rel'.split()],3)
    h=g.copy()
    h['axis']=np.where(h.pc1>.5,'ПК1 > остальных','Остальные ≥ ПК1')
    h['tailcase']=np.select([h.pair_p50>10,h.pair_q95>10],['Медиана > 10','P50 ≤ 10, Q95 > 10'],default='Q95 ≤ 10')
    h['case']=np.select([h.order8<8,h.central<=0],['Порядок или состав менялся','Перекрытие P05–P95'],default='Раздельные P05–P95')
    L['win']='Вклад W / T';h['win']=h.within;pct.add('win')
    table('Причины ширины','Доля вклада лидера и партий рассчитана по среднему парному TV. ПК1 и ПК2 описывают евклидову дисперсию долей. У малых групп оси ненадёжны. Замен требуется как минимум указанное число.',h['id g n pair_mean ratio win between pair_p50 pair_q95 over10 tailcase tail core95 minchanges top fraction er_share er_kprf pc1 pc2 axis positive1 negative1 residual'.split()],3)
    table('Партии','14 позиций каждого профиля. Вклад в среднее парное TV складывается по партиям. Квантили вычислены по отдельным долям. При нулевой дисперсии оси нагрузка не интерпретируется.',f,3)
    table('Ближайшие группы','Сосед по TV средних. Порядок — число архивных повторов с обеими группами и тем же знаком разности контраста. Жаккар здесь групповой, без поправки. Сдвиг посчитан по исходным голосам.',h['id g n nearest distance central error order8 case closer matchedH matchedM overlapH overlapM driftH driftM'.split()],3)
    table('Все пары групп','Группа А в первой позиции. Соседи = 1, если хотя бы у одной из двух групп другая ближайшая. Зазоры по сумме долей с положительной разностью. Отрицательный зазор означает перекрытие диапазонов.',p,3)
    table('Ошибки партий','Сопоставление точности представления исходных позиций. MAE — средняя абсолютная ошибка доли партии. Объяснённая доля рассчитывается отдельно для каждой позиции.',e.assign(v=e.v.map(order)),2)
    for i,(l,r) in enumerate([
        ('Охват','Средний ≤ t означает долю УИК в радиусе t п. п. от среднего своей группы. Радиус не ограничивает расстояние до другой УИК тем же t.'),
        ('Изменчивость','T и W — среднее TV с возвращением по массиву и внутри групп с весами nᵍ/n. R² TV = 1 − W/T. Вклад в R² аддитивен по группам. Отношение «Пары / массив» исключает самопары.'),
        ('Различимость','Баланс. ошибка — минимальная полусумма долей ошибок двух групп по одному порогу контраста на тех же данных. Не является внешней оценкой классификации.'),
        ('Как читать','Номера групп локальны для массива и варианта. Сортировка по ЕР использует равные дереву размеры. Округление только для вывода. Доказательства и сравнения см. в отчёте.')],10):
        sheet.write(i,0,l,hdr);sheet.write(i,1,r,body);sheet.set_row(i,42)
    w.close()
if __name__=='__main__':workbook()
