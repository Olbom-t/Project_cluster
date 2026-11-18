"""Check whole-array membership, every group size and the reported TV loss."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
from cluster import cluster_fit
from core import CFG,HERE,aggregate,distances,read_file,digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=Path,required=True)
    args=parser.parse_args()
    results={}
    for key,filename in CFG['datasets'].items():
        out=HERE/'results'/key
        frame,_,p,_=read_file(args.tables/filename)
        labels=pd.read_csv(out/'assignments.csv')
        np.testing.assert_array_equal(frame.uik,labels.uik)
        np.testing.assert_array_equal(frame.source_line,labels.source_line)
        assert frame.uik.is_unique and len(frame)==len(p)
        n=len(p); pairs=n*(n-1)//2
        info=json.loads((out/'run.json').read_text())
        assert info['n']==n and info['pairs']==pairs and info['table_sha256']==digest(args.tables/filename)
        full=distances(p,'TV')
        g=pd.read_csv(out/'clusters.csv')
        summary=pd.read_csv(out/'cluster_summary.csv')
        assert len(labels.columns)-2==len(summary)
        for (method,metric,alg,level),clusters in g.groupby(['method','metric','algorithm','level']):
            col=f'{method}.{metric}.{alg}.{level}'
            assert not labels[col].isna().any()
            observed=labels[col].value_counts().sort_index()
            expected=clusters.set_index('cluster').n.sort_index()
            np.testing.assert_array_equal(observed.index,expected.index)
            np.testing.assert_array_equal(observed.values,expected.values)
            assert observed.sum()==n
        geo=pd.read_csv(out/'geometry.csv')
        row=geo[(geo.metric=='TV')&(geo.method=='exact')].iloc[0]
        s=tuple(int(k)-1 for k in row.selected.split())
        z=distances(aggregate(p,s),'TV')
        delta=full-z
        assert np.isclose(np.quantile(delta,.95,method='inverted_cdf'),row.q95_loss)
        assert np.count_nonzero((z<=.05+1e-12)&(full>.05+1e-12))==row['n_false_0.05']
        reproduced=cluster_fit(squareform(z),'complete',[12])['12'][0]
        assert adjusted_rand_score(reproduced,labels['exact.TV.complete.12'])==1.0
        st=pd.read_csv(out/'stability_repeats.csv')
        assert (st.n==n).all() and st['repeat'].nunique()==CFG['stability_repeats']
        assert (geo.pairs==pairs).all()
        results[key]=dict(precincts=n,pairs=pairs,complete_assignments=len(summary),
                          sensitivity_repeats=st['repeat'].nunique(),recomputation_ARI=1)
    (HERE/'results'/'verification.json').write_text(json.dumps(results,indent=2,default=int))
    print(results)


if __name__=='__main__':
    main()
