import argparse,json,time
import pandas as pd
from method import *

INDEX=pd.read_csv(ROOT.parent/'inventory.csv')
OLD=ROOT.parent/'pilot3'/'revision31'/'transfer'


def run(key,tables):
    f,c,p,names=read_file(tables/INDEX.iloc[int(key)-1].source)
    src=OLD/key;old=json.loads((src/'summary.json').read_text()); g=Array(p); candidate=old['challenge']
    out=ROOT/'pilot'/key;out.mkdir(parents=True,exist_ok=True)
    stats=[];detail=[];repeat=[];local=[];ys={}
    previous=pd.read_csv(src/'groups.csv').query("profile=='final'")
    for alg in ('tree','graph'):
        for k in sorted({g.full,candidate}):
            start=time.perf_counter();yy=g.partition(k,alg,2);cost=time.perf_counter()-start
            for m in [2,5,10,20,50]:
                y=restrict(yy,m);ys[alg,k,m]=y;v,rows=g.stats(y,True)
                info=dict(algorithm=alg,mask=k,m=m,seconds=cost)
                stats.append(dict(**info,**v))
                detail.extend(dict(**info,**r) for r in rows)
    for j in range(8):
        _,q=sample(c,6400+j);tr=Array(q)
        for alg in ('tree','graph'):
            for k in sorted({g.full,candidate}):
                yy=tr.partition(k,alg,2)
                for m in [2,5,10,20,50]:
                    z=restrict(yy,m);y=ys[alg,k,m]
                    v,_=g.stats(z);repeat.append(dict(algorithm=alg,mask=k,m=m,rep=j,ari=ari(y,z),
                        good_original=v['good_coverage'],F_original=v['F']))
    base=pd.DataFrame(stats).merge(pd.DataFrame(repeat).groupby(['algorithm','mask','m']).ari.mean().reset_index())
    save(out/'approaches.csv',base);save(out/'clusters.csv',detail);save(out/'repeats.csv',repeat)
    # Geometry ablation on original v3 shortlist; evaluate cluster outcomes even for rejected geometry.
    for k in [g.full,*bank(p)]:
        dist=g.distances(k);met=g.geo(dist,detail=True)
        for alg in ('tree','graph'):
            y=g.partition(k,alg,10,dist);v,_=g.stats(y)
            local.append(dict(algorithm=alg,mask=k,**met,**v))
    save(out/'local_ablation.csv',local)
    oldrep=pd.read_csv(src/'repeats.csv')
    oldF=previous.F5;sz=previous.n
    legacy=dict(k=len(sz),F=old['F'],worst=old['worst'],covered=old['covered'],coverage=old['coverage'],
        largest=int(sz.max()),heterogeneous_n=int(sz[(sz>1)&(oldF<.9-TOL)].sum()),
        singles=old['singletons'],ari=old['ari'],seconds=old['seconds'],mask=old['final'],
        largest_F=float(oldF[sz.idxmax()]))
    (out/'legacy.json').write_text(json.dumps(legacy,indent=2))
    print(key,base[(base.m==10)&(base['mask']==g.full)][['algorithm','k','coverage','F','ari']].to_dict('records'),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('tables',type=Path);args=a.parse_args()
    for key in ['01','11','12']:run(key,args.tables)
