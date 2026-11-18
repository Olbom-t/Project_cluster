"""Independent checks of the contraction identities, counts and exact pruning."""
import argparse
import json
from itertools import combinations
from math import ceil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from core import CFG,HERE,aggregate,codes,digest,distances,read_file,split_tik
from certify import certify
from selection import order_key


def weighted_js(a,b,w):
    mix=w*a+(1-w)*b
    return (w*rel_entr(a,mix).sum()+(1-w)*rel_entr(b,mix).sum())/np.log(2)


def identities(p,rng):
    errors=np.zeros(3)
    d=p.shape[1]
    for _ in range(400):
        a,b=p[rng.choice(len(p),2,replace=False)]
        size=rng.integers(1,d-1)
        s=tuple(sorted(rng.choice(d,size,replace=False)))
        rest=sorted(set(range(d))-set(s))
        aa=a[rest];bb=b[rest]; ma=aa.sum(); mb=bb.sum()
        delta=aa-bb
        expected=[min(delta.clip(min=0).sum(),(-delta).clip(min=0).sum()),0,0]
        if ma>0 and mb>0:
            u,v=aa/ma,bb/mb
            expected[1]=np.sqrt(ma*mb)*np.sum((np.sqrt(u)-np.sqrt(v))**2)/2
            expected[2]=(ma+mb)/2*weighted_js(u,v,ma/(ma+mb))
        x=np.array([a,b]); y=aggregate(x,s)
        observed=[]
        for metric,power in [('TV',1),('H',2),('JSroot',2)]:
            observed.append(float(distances(x,metric)[0]**power-distances(y,metric)[0]**power))
        errors=np.maximum(errors,abs(np.array(expected)-observed))
    assert max(errors)<1e-12,errors
    return errors.tolist()


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--tables',type=Path,required=True)
    args=a.parse_args()
    rng=np.random.default_rng(711)
    results={}
    for key,file in CFG['datasets'].items():
        base=HERE/'results'/key
        f,_,x,_=read_file(args.tables/file)
        groups=split_tik(f); p=x[groups=='fit']
        split=pd.read_csv(base/'split.csv')
        assert (split.split==groups).all() and split.groupby('tik').split.nunique().max()==1
        info=json.loads((base/'run.json').read_text())
        assert info['table_sha256']==digest(args.tables/file) and info['config_sha256']==digest(HERE/'config.json')
        cert=pd.read_csv(base/'all_pair_certificate.csv')
        assert ((cert.skipped_leaves_by_bound+cert.scored_leaves)==cert.candidates).all()
        c=pd.read_csv(base/'cluster_summary.csv')
        s=c[(c.task=='refit')&(c.method=='full')&(c.level=='height')].iloc[0]
        assert s.diameter<=.05+1e-12 and s['F_0.05']==1
        for row in pd.read_csv(base/'examples.csv').itertuples():
            u,v=[np.array(json.loads(count))/valid for count,valid in
                [(row.counts_a,row.valid_a),(row.counts_b,row.valid_b)]]
            direct=0.5*np.abs(u-v).sum(),np.linalg.norm(np.sqrt(u)-np.sqrt(v))/np.sqrt(2),np.sqrt(max(0.,weighted_js(u,v,.5)))
            assert np.allclose(direct,[row.TV,row.H,row.JSroot],atol=1e-11,rtol=0)
        errors=identities(p,rng)
        # Direct distances for every candidate on a small independent real subproblem.
        z=p[rng.choice(len(p),45,replace=False),:min(7,p.shape[1])].copy()
        z=z[z.sum(1)>0]; z=z/z.sum(1)[:,None]
        full=distances(z,'TV'); d=z.shape[1]; m=d//2
        def direct_score(s):
            loss=full-distances(aggregate(z,s),'TV')
            k=ceil(.95*len(loss))-1
            return order_key((np.sort(loss)[k],loss.mean()),s)
        best=min(combinations(range(d),m),key=direct_score)
        checked=certify(z,m,tuple(range(m)))
        assert checked['selected']==codes(best)
        results[key]=dict(identity_max_abs_errors=errors,independent_brute_force_size=m,
                          independent_brute_force_subset=codes(best),counts_and_examples='passed')
    (HERE/'results'/'validation.json').write_text(json.dumps(results,indent=2))
    print(results)


if __name__=='__main__':
    main()
