"""Explain the previous full-profile fallback and quantify single-feature perturbations."""
from study import *
from diagnose import winners


def gates(key):
    prev=HERE.parent/'pilot2'/'results'/key
    geo=pd.read_csv(prev/'geometry.csv').query("repr=='pool'")
    old=geo.merge(pd.read_csv(prev/'relaxed_partitions.csv'),on='mask')
    full=old.loc[old.m.idxmax()];data=old[old.m<full.m].copy()
    filters={'Q99':data.q99<=.01+TOL,'false':data.risk_5<=.10+TOL,
             'U':data.utility>=full.utility-TOL,'coverage':data.coverage>=full.coverage-TOL,
             'singletons':data.singletons<=full.singletons,'k':data.k<=full.k}
    union=np.ones(len(data),bool);mask_frame=pd.DataFrame(filters,index=data.index)
    rows=[]
    for name,pas in filters.items():
        union &= pas
        other=mask_frame.drop(columns=name).all(axis=1)
        rows.append(dict(condition=name,total=len(data),alone_pass=pas.sum(),cumulative_pass=union.sum(),
                         all_other_pass=other.sum(),fails_only_this=(~pas&other).sum()))
    for c,v in filters.items():data['pass_'+c]=v
    save(HERE/'results'/key/'previous_gates.csv',rows);save(HERE/'results'/key/'previous_mask_gates.csv',data)


def single(key,tables):
    start=time.perf_counter()
    out=HERE/'results'/key;f,c,p,names=read_file(tables/DEV[key]);ref=graph(p);d=p.shape[1]
    full=(1<<d)-1
    v=pd.read_csv(out/'single_drops.csv');base_labels={}
    selected={j:parts(full^(1<<j),d) for j in range(d)}
    selected[-1]=tuple(range(d))
    for j,s in selected.items():
        base_labels[j]=adaptive(tree_view(tv(p[:,s]),ref),ref)
    runs=[]
    for rep in range(8):
        q=draw(c,.95,rep);g=graph(q)
        for j,s in selected.items():
            z=adaptive(tree_view(tv(q[:,s]),g),g)
            runs.append(dict(removed=j+1,rep=rep,ari=adjusted_rand_score(base_labels[j],z)))
    a=pd.DataFrame(runs);save(out/'single_drop_repeats.csv',a)
    lookup=a.groupby('removed').ari.mean();v['ari']=v.removed.map(lookup)
    v['ari_delta']=v.ari-lookup[0]
    b=pd.read_csv(out/'candidates.csv').query('mask==@full').iloc[0]
    for h in ('coverage','F','k','singletons'):
        v[h+'_delta']=v[h]-b[h]
    save(out/'single_effects.csv',v)
    z=pd.read_csv(out/'candidates.csv');z=z[z.m==d-2].copy()
    z['pooled']=z['mask'].map(lambda k:codes(parts(full^k,d)))
    for h in ('coverage','F','k','singletons'):z[h+'_delta']=z[h]-b[h]
    save(out/'pair_merges.csv',z)
    print(key,'singles',round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);a=ap.parse_args()
    for key in DEV:gates(key);single(key,a.tables)
