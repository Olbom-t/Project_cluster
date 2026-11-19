"""Per-group matched stability for both pilot methods, with their own feature selection."""
import argparse,time,pandas as pd
from method import *
from pilot import INDEX,OLD


def main(tables):
    for key in ['01','11','12']:
        _,c,p,names=read_file(tables/INDEX.iloc[int(key)-1].source);g=Array(p);out=ROOT/'pilot'/key
        result=[];detail=[]
        for alg in ('tree','graph'):
            start=time.perf_counter();final,first,models,gate=decide(c,g,alg,5,910000,16)
            y=models[final];v,rows=g.stats(y,True);aris=[];jac=[]
            for j in range(8):
                _,q=sample(c,6400+j);tr=Array(q)
                z=tr.partition(final,alg,5);aris.append(ari(y,z));jac.append(overlap(y,z))
            for i,r in enumerate(rows):
                detail.append(dict(algorithm=alg,mask=final,**r,J_mean=np.mean(np.array(jac)[:,i])))
            result.append(dict(algorithm=alg,mask=final,columns=final.bit_count()+(final!=g.full),
              seconds=time.perf_counter()-start,ari=np.mean(aris),median_size=np.median([r['n'] for r in rows]) if rows else 0,**v))
        save(out/'selected_approaches.csv',result);save(out/'selected_groups.csv',detail)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('tables',type=Path);main(a.parse_args().tables)
