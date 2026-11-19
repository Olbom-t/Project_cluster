"""Auxiliary resolution and feasibility diagnostics. Preserve the main protocol."""
import argparse,json
import pandas as pd
from method import *
from pilot import INDEX,OLD


def ceiling(deg,tau_count,m,cap=None):
    n=len(deg);alpha=.9
    if m>n:return 0,0
    weight=np.minimum(1.,deg/(m-1))
    b=np.arange(1,n+1)
    eligible=b[np.cumsum(np.sort(weight)[::-1])+TOL>=alpha*b]
    unlim=min(int(np.floor(np.sum(deg>0)/np.sqrt(alpha)+TOL)),int(eligible[-1]) if len(eligible) else 0,n)
    with_cap=unlim if cap is None else min(unlim,int(np.floor((cap+np.sqrt(cap**2+8*cap*tau_count/alpha))/2+TOL)))
    return unlim,with_cap


def run(key,tables):
    out=ROOT/'pilot'/key
    _,_,p,_=read_file(tables/INDEX.iloc[int(key)-1].source);n,d=p.shape
    g=Array(p);ab=pd.read_csv(out/'local_ablation.csv')
    for i,r in ab.iterrows():
        y=g.partition(int(r['mask']),r.algorithm,5);v,_=g.stats(y)
        for c,val in v.items():ab.loc[i,c]=val
    save(out/'local_at_five.csv',ab)
    _,radii=nearest(g.mat)
    levels=[]
    for name,t in [('absolute3',.03),('absolute5',.05),('absolute7',.07),('relative10',np.quantile(radii,.5,method='inverted_cdf'))]:
        tr=Array(p,t);z=tr.partition(tr.full,'graph',2)
        for m in [2,5,10,20,50]:
            y=restrict(z,m);v,_=tr.stats(y);u,_=g.stats(y)
            levels.append(dict(scale=name,tau=t,m=m,k=v['k'],coverage=v['coverage'],F=v['F'],abs5_F=u['F'],
                abs5_good_coverage=u['good_coverage'],abs5_bad=u['bad']))
    save(out/'thresholds.csv',levels)
    # Controlled comparison on exactly the same complete-linkage tree, same previously selected mask and cap.
    # Report all old groups and the catalogue formed by marking its failed groups unassigned.
    old=json.loads((OLD/key/'summary.json').read_text())
    prev=pd.read_csv(OLD/key/'groups.csv').query("profile=='final'")
    labels=pd.read_csv(OLD/key/'labels.csv').final.to_numpy()
    partial=labels.copy()
    partial[~np.isin(labels,prev.query('n>=2 and F5>=0.899999999999').cluster)]=-1
    rows=[]
    for case,lab in [('old_qualified_only',partial),('tree_confirmed_cap30_m2',restrict(g.partition(old['final'],'tree',2),2,30)),
                     ('tree_confirmed_uncapped_m2',g.partition(old['final'],'tree',2))]:
        v,_=g.stats(lab);rows.append(dict(case=case,**v))
    save(out/'objective_control.csv',rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);a=ap.parse_args()
    for key in ['01','11','12']:run(key,a.tables)
