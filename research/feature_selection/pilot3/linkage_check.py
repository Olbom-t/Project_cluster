"""Compare tree constraints at exactly the same practical caps and absolute criterion."""
from study import *


def main(tables):
    for key,file in DEV.items():
        _,counts,p,_=read_file(tables/file)
        n=len(p);g=graph(p);runs=[];base={};metrics=[]
        for rep in range(-1,8):
            ref=g if rep<0 else graph(draw(counts,.95,rep))
            for alg in ('complete','average','single'):
                t=tree_view(ref.dist,ref,method=alg)
                for cap in [10,30,100]:
                    y=adaptive(t,ref,cap)
                    if rep<0:
                        base[alg,cap]=y;qa,_=quality(y,g)
                        metrics.append(dict(algorithm=alg,cap=cap,**qa))
                    else:runs.append(dict(algorithm=alg,cap=cap,rep=rep,ari=adjusted_rand_score(base[alg,cap],y)))
        df=pd.DataFrame(runs);save(HERE/'results'/key/'linkage_repeats.csv',df)
        save(HERE/'results'/key/'linkages.csv',pd.DataFrame(metrics).merge(df.groupby(['algorithm','cap']).ari.mean().reset_index()))
        print(key,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);main(ap.parse_args().tables)
