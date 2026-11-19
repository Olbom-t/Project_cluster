"""Compare objective-specific masks within each size and isolate the sources of instability."""
import argparse
from study import *


def winners(frame):
    rows=[]
    for m,grp in frame.groupby('m'):
        for rule,cols,asc in [('A',['mean','mask'],[True,True]),
                ('B',['risk','near_01','mean','mask'],[True,False,True,True]),
                ('C',['coverage','F','singletons','k','mask'],[False,False,True,True,True])]:
            idx=grp.sort_values(cols,ascending=asc,na_position='last').iloc[0]
            rows.append(dict(rule=rule,**idx.to_dict()))
    return pd.DataFrame(rows)


def per_size(key,tables):
    out=HERE/'results'/key
    f,counts,p,_=read_file(tables/DEV[key]);ref=graph(p);d=p.shape[1]
    cand=pd.read_csv(out/'candidates.csv');w=winners(cand)
    rows=[];original={}
    for k in w['mask'].unique():
        original[k]=adaptive(tree_view(tv(aggregate(p,parts(k,d))),ref),ref)
    for rep in range(8):
        q=draw(counts,.95,rep);g=graph(q);trials=[];labels={}
        for r in cand.itertuples():
            k=r.mask;dist=tv(aggregate(q,parts(k,d)))
            v=metrics(g,dist);y=adaptive(tree_view(dist,g),g);qual,_=quality(y,g)
            labels[k]=y
            trials.append(dict(m=r.m,mask=k,**v,**qual))
        now=winners(pd.DataFrame(trials)).set_index(['rule','m'])
        for r in w.itertuples():
            k=int(now.loc[(r.rule,r.m),'mask']);base=r.mask
            rows.append(dict(rule=r.rule,m=r.m,rep=rep,base=base,trial=k,exact=base==k,
                             jaccard=(base&k).bit_count()/(base|k).bit_count(),
                             ari_fixed=adjusted_rand_score(original[base],labels[base]),
                             ari_reselect=adjusted_rand_score(original[base],labels[k])))
        save(out/'objective_repeats.csv',rows)
    stats=pd.DataFrame(rows).groupby(['rule','m'])[['exact','jaccard','ari_fixed','ari_reselect']].mean().reset_index()
    save(out/'objectives_by_size.csv', w.merge(stats,on=['rule','m']))
    print('objectives',key,flush=True)


def detail(key,tables):
    out=HERE/'results'/key
    f,counts,p,_=read_file(tables/DEV[key]);ref=graph(p);n,d=p.shape;v=counts.sum(1)
    full=2**d-1
    base=tree_view(ref.dist,ref);old_k=int(pd.read_csv(out/'thresholds.csv').query("scenario=='abs5'").iloc[0].U_opt_k)
    original={str(k):cut_tree(base.tree,n_clusters=k).ravel() for k in LEVELS+[old_k]}
    original['optU']=original[str(old_k)]
    original['cap30']=adaptive(base,ref)
    q10=np.quantile(v,.1,method='inverted_cdf'); small=v<=q10
    rows=[];groups=[]
    def evaluate(t,g,r,frac,mode,q):
        for tag,y in original.items():
            if tag=='cap30':z=adaptive(t,g)
            elif tag=='optU':
                attach_edges(t,g,TAU);good=(t.size>1)&(t.f[:,0]>=.9-TOL)
                def totals(a):return np.cumsum(a[n:]-a[t.left]-a[t.right])[::-1]
                cov=totals(t.size*good);u=totals(t.utility[:,0]*good)/n
                singles=(n-np.cumsum((t.left<n).astype(int)+(t.right<n).astype(int)))[::-1]
                k=np.lexsort((np.arange(1,n),singles,-cov,-u.round(12)))[0]+1
                z=cut_tree(t.tree,n_clusters=k).ravel()
            else:z=cut_tree(t.tree,n_clusters=int(tag)).ravel()
            ari=adjusted_rand_score(y,z)
            rows.append(dict(fraction=frac,rep=r,scope=mode,level=tag,ari=ari,k=z.max()+1,
                             ari_small=adjusted_rand_score(y[small],z[small]),ari_other=adjusted_rand_score(y[~small],z[~small]),
                             small_n=small.sum(),small_max_valid=q10,drift_small=np.abs(q-p).sum(1)[small].mean()/2,
                             drift_other=np.abs(q-p).sum(1)[~small].mean()/2))
            if tag in ('optU','cap30') and mode=='all':
                for c,j in enumerate(best_overlap(y,z)):groups.append(dict(fraction=frac,rep=r,level=tag,cluster=c,n=np.sum(y==c),J=j))
    for frac in FRACTIONS:
        for r in range(24):
            q=draw(counts,frac,r)
            for mode in (['all','small_only','other_only'] if frac==.8 and r<12 else ['all']):
                z=q if mode=='all' else np.where((small if mode=='small_only' else ~small)[:,None],q,p)
                g=graph(z);t=tree_view(g.dist,g);evaluate(t,g,r,frac,mode,z)
        save(out/'intensity.csv',rows)
        save(out/'group_repeats.csv.gz',groups)
    print('intensity',key,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['objective','intensity']);ap.add_argument('key',choices=DEV)
    ap.add_argument('tables',type=Path);args=ap.parse_args()
    (per_size if args.mode=='objective' else detail)(args.key,args.tables)
