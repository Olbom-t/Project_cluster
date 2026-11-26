"""Audit the second receipt against both original series, preserving physical CSV line numbers."""
import csv
import hashlib
import io
import re
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile

D=Path(__file__).resolve().parent
P=D.parent
def read(raw):
    return list(csv.reader(io.StringIO(raw.decode('cp1251')),delimiter=';'))
def sha(raw):
    return hashlib.sha256(raw).hexdigest()
def save(path,rows,header=None):
    path.parent.mkdir(exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        if header:
            w=csv.writer(out);w.writerow(header);w.writerows(rows)
        else:
            w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def loadcsv(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def run():
    template={}
    historical=set()
    with ZipFile(P/'source_csv.zip') as z:
        for name in z.namelist():
            h,*rows=read(z.read(name))
            pres='президент' in name
            template.setdefault(pres,h)
            n=h.index('uik'); d=4 if pres else 14
            assert h[n+1: n+13+d]==template[pres][template[pres].index('uik')+1:template[pres].index('uik')+13+d]
            for r in rows:
                historical.add((pres,r[n],tuple(r[n+1:n+13+d])))
    registry=[]; edits=[]; removed=[]; pct_log=[]; fields=[]; fingerprints={}; overlaps=[]
    prev=loadcsv(P/'EV1_results/registry.csv')
    for old in prev:
        i=int(old['id']);fname=old['file'];p=D/'original'/fname;data=p.read_bytes()
        region,kind=p.stem.rsplit('_',1);pres=kind=='президент'; d=4 if pres else 14
        h,*rows=read(data); ref=template[pres]; idx=2 if pres else 3
        header=['region',*ref] if pres else ref
        position=([0,1,2,*range(3,15),15,17,19,21,16,18,20,22] if pres else list(range(len(h))))
        assert (pres and h==ref+['']) or (not pres and h==ref)
        for new_pos,old_pos in enumerate(position):
            fields.append(dict(id=i,колонка_вход=old_pos+1,старый_заголовок=h[old_pos],колонка_исправленная=new_pos+1,исправленный_заголовок=header[new_pos]))
        oldrows=read((P/'EV1_results/original'/fname).read_bytes())[1:]
        old_index=defaultdict(list)
        for n,r in enumerate(oldrows,2):old_index[tuple(r)].append(n)
        seen=set();fixed=[];normal=[];count=Counter();sign=set();kept_old=set()
        for n,r in enumerate(rows,2):
            original_line=old_index[tuple(r)].pop(0)
            kept_old.add(original_line)
            assert len(r)==len(h)
            rr=[r[k] for k in position]
            fixed.append(rr)
            u=rr[idx];status='включена';issue='';votes=[]
            if not any(x.strip() for x in rr):status='пустая строка'
            else:
                assert rr[0]==region
                controls=list(map(int,rr[idx+1:idx+13]))
                votes=list(map(int,rr[idx+13:idx+13+d]))
                assert min(controls+votes)>=0 and controls[1]==sum(controls[2:6])+controls[10]-controls[11]
                assert controls[8]+controls[9]==controls[6]+controls[7] and sum(votes)==controls[9]
                if not u and i==20 and rr[2]=='Дистанционное электронное голосование' and controls[0]==20772 and sum(votes)==18621:
                    status='региональный агрегат ДЭГ'
                else:
                    assert re.fullmatch(r'УИК №\s*\d+',u) and u not in seen and controls[9]>0
                    seen.add(u)
                    sig=(pres,u,tuple(map(str,controls+votes)))
                    assert sig not in historical
                    sign.add(sig)
                    normal.append([n,u,*votes])
                if pres:
                    for b,(v,t) in enumerate(zip(votes,rr[-4:])):
                        expected=100*v/(controls[8]+controls[9])
                        try: diff=abs(float(t.replace(',','.'))-expected)
                        except ValueError: diff=None
                        if diff is None or diff>.00500001:
                            cause='нечисловая запись' if diff is None else 'расхождение с округлением'
                            count[cause]+=1
                            pct_log.append(dict(id=i,line=n,uik=u,candidate=ref[14+b],raw_percent=t,calculated_percent=expected,issue=cause))
            edits.append(dict(id=i,строка=n,строка_первой_поставки=original_line,УИК=u,решение=status,преобразование='исправлен заголовок, пары разнесены по схеме эталона' if pres else 'поля совпали с эталоном'))
            count[status]+=1
        for n,r in enumerate(oldrows,2):
            if n not in kept_old:
                reason='посторонняя территория' if r[0]!=region else 'протокол без счётчиков' if not any(r[idx+1:]) else 'иная'
                assert reason!='иная'
                removed.append(dict(id=i,строка_первой_поставки=n,территория=r[0],УИК=r[idx] if r[0]==region else '',основание=reason))
        labels=header[idx+13:idx+13+d]
        assert len(set(labels))==d
        dest=D/'normalized'/f'{i}.csv';save(dest,normal,['source_line','uik',*['votes | '+x for x in labels]])
        corrected=D/'corrected'/p.name;save(corrected,fixed,header)
        for j,v in fingerprints.items():overlaps.append(dict(id1=j,id2=i,совпадающих_сигнатур=len(v&sign)))
        fingerprints[i]=sign
        registry.append(dict(id=i,file=fname,year=2024 if pres else 2021,source='сведения поставщика, тот же способ получения, что и 12 исторических файлов',sha256=sha(data),first_sha256=old['sha256'],corrected_sha256=sha(corrected.read_bytes()),normalized_sha256=sha(dest.read_bytes()),raw_rows=len(rows),eligible=len(normal),features=d,valid_votes=sum(sum(r[2:]) for r in normal),empty=count['пустая строка'],deg=count['региональный агрегат ДЭГ'],removed_from_first=len(oldrows)-len(kept_old),pct_text=count['нечисловая запись'],pct_mismatch=count['расхождение с округлением']))
    assert not any(r['совпадающих_сигнатур'] for r in overlaps)
    for name,records in [('registry',registry),('row_log',edits),('removed_by_supplier',removed),('percent_log',pct_log),('column_map',fields),('cross_file',overlaps)]:save(D/(name+'.csv'),records)
if __name__=='__main__':run()
