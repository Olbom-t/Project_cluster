"""EV1 receipt and row-level audit. Historical overlaps use original integer counts."""
import csv
import hashlib
import io
from pathlib import Path
from collections import Counter, defaultdict
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
def digest(b):return hashlib.sha256(b).hexdigest()
def table(path,rows):
    with path.open('w', encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
def decode(b):
    return list(csv.reader(io.StringIO(b.decode('cp1251')),delimiter=';'))
def audit():
    oldkeys=defaultdict(set); oldrows=defaultdict(set); oldhash=set()
    with ZipFile(ROOT.parent/'source_csv.zip') as z:
        for name in z.namelist():
            b=z.read(name);oldhash.add(digest(b));h,*rows=decode(b)
            start=h.index('uik')+1;d=14 if '_дума' in name else 4
            for r in rows:
                oldrows[tuple(r)].add(name)
                if len(r)>=start+12+d:oldkeys[(d,r[start-1].strip(),tuple(r[start:start+12+d]))].add(name)
    batch=sorted((digest(p.read_bytes()),p) for p in (ROOT/'original').glob('*.csv'))
    reg=[];logs=[]; signatures=defaultdict(set)
    for i,(sha,p) in enumerate(batch,13):
        region,kind=p.stem.rsplit('_',1);d=14 if kind=='дума' else 4
        h,*rows=decode(p.read_bytes())
        count=Counter();foreign=Counter(); refs=Counter(); local=[];seen=set()
        for n,r in enumerate(rows,2):
            target=r[0]==region if r else False
            blank=not any(cell.strip() for cell in r)
            s=h.index('uik')+1 if d==14 or not target else 3
            digits=list(range(s+12,s+12+d)) if d==14 or not target else [15,17,19,21]
            # Historical presidential suffixes can contain one trailing empty field.
            matches=oldrows.get(tuple(r),set())|oldrows.get(tuple(r[:-1]),set()) if r and not r[-1] else oldrows.get(tuple(r),set())
            errors=[];v=[];u=r[s-1].strip() if len(r)>=s else ''
            if not blank:
                try:
                    nums=list(map(int,r[s:s+12]));v=[int(r[k]) for k in digits]
                    if min(nums+v)<0 or sum(v)!=nums[9] or nums[8]+nums[9]!=nums[6]+nums[7] or nums[1]!=sum(nums[2:6])+nums[10]-nums[11]:errors.append('balance')
                    if not nums[9]:errors.append('zero_valid')
                    matches=matches|oldkeys.get((d,u,tuple(str(x) for x in nums+v)),set())
                    signatures[(kind,u,tuple(nums+v))].add(i)
                except (ValueError,IndexError): errors.append('incomplete_or_noninteger')
            if blank:count['blank']+=1
            elif not target:
                count['foreign']+=1;foreign[r[0]]+=1
            else:
                count['target']+=1
                if u in seen or not u:errors.append('duplicate_or_missing_id')
                seen.add(u)
                if not errors:
                    count['balanced']+=1
                    local.append(dict(source_line=n,uik=u,**dict(zip(('votes | '+x for x in h[s+12:s+12+d]),v))))
                for err in errors:count[err]+=1
            if matches:count['historical']+=1;refs.update(matches)
            logs.append(dict(id=i,line=n,target=target,blank=blank,uik=u,historical=' | '.join(sorted(matches)),issue=';'.join(errors)))
        flags=[]
        if count['foreign']:flags.append('смешение массивов')
        if d==4:flags.append('заголовок расходится с данными')
        if count['incomplete_or_noninteger']:flags.append('неполные счётчики')
        if count['duplicate_or_missing_id'] or count['balance']:flags.append('ошибка идентификатора или баланса')
        reg.append(dict(id=i,file=p.name,sha256=sha,input_rows=len(rows),target=count['target'],balanced=count['balanced'],foreign=count['foreign'],blank=count['blank'],historical_matches=count['historical'],historical_files=' | '.join(sorted(refs)),missing=count['incomplete_or_noninteger'],source='пользовательская поставка; первоисточник и дата выгрузки не представлены',status='; '.join(flags) or 'технически допустим; происхождение требует подтверждения',same_old_file=sha in oldhash,normalized_sha256=''))
        if not flags and sha not in oldhash:
            dest=ROOT/'normalized';dest.mkdir(exist_ok=True)
            table(dest/f'{i}.csv',local);reg[-1]['normalized_sha256']=digest((dest/f'{i}.csv').read_bytes())
    table(ROOT/'registry.csv',reg);table(ROOT/'row_audit.csv',logs)
    cross=[dict(left=a,right=b,matching_signatures=sum(a in v and b in v for v in signatures.values())) for a in range(13,21) for b in range(a+1,21)]
    table(ROOT/'cross_file.csv',cross)
if __name__=='__main__':audit()
