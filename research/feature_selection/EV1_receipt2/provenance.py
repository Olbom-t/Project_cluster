"""Independent row check of named original counts against a pinned public reference."""
import csv
import io
import sys
from collections import defaultdict
from zipfile import ZipFile
from intake2 import D,loadcsv,save,sha,Path

REV='a6530610baf200b15442239511a1375c51ba1cb5'
def check(source):
    registry=loadcsv(D/'registry.csv')
    records=[];remaining=[];summary=[];discrepancies=[]
    for year in (2021,2024):
        subset={r['file'].rsplit('_',1)[0]:r for r in registry if int(r['year'])==year}
        path=source/f'{year}.csv.zip'
        with ZipFile(path) as z, z.open(f'{year}.csv') as raw:
            reader=csv.DictReader(io.TextIOWrapper(raw,encoding='utf-8-sig',newline=''))
            ref=defaultdict(dict)
            for n,r in enumerate(reader,2):
                reg=r['region']
                if reg in subset:
                    u=r['uik']
                    ref[reg].setdefault(u,[]).append((n,r))
        for reg,entry in subset.items():
            rid=int(entry['id'])
            received=loadcsv(D/'corrected'/entry['file'])
            start=list(received[0]).index('uik')+1
            fields=list(received[0])[start:start+12+int(entry['features'])]
            total=0; matched=set()
            for line,r in enumerate(received,2):
                if not r['region']:continue
                key=r['uik']
                matches=[(n,h) for n,h in ref[reg].get(key,[]) if all(r[k]==h[k] for k in fields[12:])]
                if len(matches)!=1:
                    raise ValueError((rid,line,key,len(matches)))
                n,h=matches[0]
                assert n not in matched
                matched.add(n);total+=1
                delta=[k for k in fields if r[k]!=h[k]]
                for k in delta:
                    discrepancies.append(dict(id=rid,source_line=line,uik=key,field=k,submitted=r[k],archive=h[k],reference_line=n))
                records.append(dict(id=rid,source_line=line,uik=key,archive_line=n,matched_fields=len(fields)-len(delta),matched_votes=len(fields)-12,protocol_url=h.get('url','')))
            for u,unseen in ref[reg].items():
                for n,h in unseen:
                    if n not in matched:
                        remaining.append(dict(id=rid,uik=u,reference_line=n,valid=h[fields[9]],reason='внешняя строка вне поставки',**{k:h[k] for k in fields[12:]}))
            summary.append(dict(id=rid,year=year,region=reg,file_rows_verified=total,numeric_fields_checked=len(fields),control_mismatches=sum(v["id"]==rid for v in discrepancies),
                                unmatched_source_rows=sum(len(a) for a in ref[reg].values())-len(matched),
                                sha256_public_zip=sha(path.read_bytes()),commit=REV,
                                public_source=f'https://github.com/dkobak/elections/blob/{REV}/data/{year}.csv.zip'))
    save(D/'external_control_differences.csv',discrepancies);save(D/'external_row_check.csv',records);save(D/'external_sources.csv',sorted(summary,key=lambda x:x['id']))
    save(D/'external_only.csv',remaining,['id','uik','reference_line','valid','reason']) if not remaining else save(D/'external_only.csv',remaining)
if __name__=='__main__':check(Path(sys.argv[1]))
