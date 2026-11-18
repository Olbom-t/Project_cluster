"""Leave-one-probe-TIK sensitivity and a descriptive fixed-k Pareto comparison."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from core import CFG,HERE,aggregate,distances,read_file,split_tik,save_table


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    args=parser.parse_args()
    for key,file in CFG['datasets'].items():
        root=args.out/key
        df,_,x,_=read_file(args.tables/file)
        idx=split_tik(df)=='probe'
        q=x[idx]; tik=df.tik.to_numpy()[idx]
        geo=pd.read_csv(root/'probe_geometry.csv')
        baseline=geo[(geo.method=='exact')&(geo.metric=='TV')].iloc[0]
        keep=tuple(int(s)-1 for s in baseline.selected.split())
        full=distances(q,'TV'); reduced=distances(aggregate(q,keep),'TV')
        a,b=np.triu_indices(len(q),1)
        rows=[]
        for g in sorted(set(tik)):
            incl=(tik[a]!=g)&(tik[b]!=g)
            near=(reduced<=.05+1e-12)&incl
            rows.append(dict(omitted=g,pairs=incl.sum(),reduced_close=near.sum(),
                    false_close=np.sum(near&(full>.05+1e-12))/near.sum(),
                    q95_loss=np.quantile((full-reduced)[incl],.95,method='inverted_cdf')))
        save_table(root,'omit_one_probe_tik',rows)
        c=pd.read_csv(root/'cluster_summary.csv')
        c=c[(c.level==str(CFG['stability_k']))&(c.metric=='TV')&(c.task=='transfer')]
        st=pd.read_csv(root/'stability.csv')
        g=geo[geo.metric=='TV'][['method','q95_loss','overlap_10','max_loss']]
        t=c.merge(st,on=['method','algorithm'],suffixes=('','_rep')).merge(g,on='method')
        rows=[]
        for alg,v in t.groupby('algorithm'):
            for _,r in v.iterrows():
                rows.append(dict(algorithm=alg,method=r.method,
                         dimensions=x.shape[1]-1 if r.method=='full' else len(r.selected.split()),
                         q95_loss=r.q95_loss,max_loss=r.max_loss,overlap_10=r.overlap_10,
                         worst_F05=r['worst_F_0.05'],F05=r['F_0.05'],ari=r.ari_mean,
                         stable_good_coverage=r.coverage_stable_good_min5))
        for r in rows:
            def objective(row):
                return np.array([row['dimensions'],row['q95_loss'],row['max_loss']]+
                         [-row[k] for k in ['overlap_10','worst_F05','F05','ari','stable_good_coverage']])
            value=objective(r)
            r['dominated_by']=' '.join(other['method'] for other in rows if other['algorithm']==r['algorithm']
                       and np.all(objective(other)<=value+1e-12) and np.any(objective(other)<value-1e-12))
        save_table(root,'pareto_k12',rows)


if __name__=='__main__':
    main()
