"""Additional Monte Carlo precision for every originally proposed reduction; primary decision stays locked."""
from transfer import *


def main(key,tables):
    out=HERE/'transfer'/key
    summary=json.loads((out/'summary.json').read_text())
    ch,full=summary['challenge'],summary['initial']
    if ch==full:return
    _,counts,p,_=read_file(tables/summary['file'])
    labels=pd.read_csv(out/'labels.csv')
    y=labels.challenger.to_numpy();b=labels.full.to_numpy()
    rows=pd.read_csv(out/'repeats.csv').to_dict('records');start=time.perf_counter()
    for r in range(20,80):
        q=draw(counts,.95,100+r)
        _,v,z,selected=fit(q,False,{ch})
        rows.append(dict(rep=r,trial=selected,same=selected==ch,jaccard=(selected&ch).bit_count()/(selected|ch).bit_count(),
             ari_ch=adjusted_rand_score(y,z[ch]),ari_full=adjusted_rand_score(b,z[full]),
             ari_reselect=adjusted_rand_score(y,z[selected]),F_ch=v[ch]['F'],F_full=v[full]['F'],
             coverage_ch=v[ch]['coverage'],coverage_full=v[full]['coverage']))
    tr=pd.DataFrame(rows)
    save(out/'precision_80.csv',tr)
    result=assess(tr);result.update(repeats=80,additional_seconds=time.perf_counter()-start,
                                   mean_ari_delta=(tr.ari_ch-tr.ari_full).mean())
    (out/'precision.json').write_text(json.dumps(result,indent=2))
    print(key,result,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);ap.add_argument('key');a=ap.parse_args();main(a.key,a.tables)
