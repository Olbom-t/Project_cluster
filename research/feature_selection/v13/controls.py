"""Controlled interventions using versioned upstream routines, without changing them."""
from study13 import *
sys.modules.pop('engine',None)
sys.path.insert(0,str(BASE/'v5'))
import engine as archived_engine
sys.path.pop(0)
sys.path.insert(0,str(BASE/'v12'))
from structure12 import old,setting,GRID
from scipy.cluster.hierarchy import linkage,cut_tree
from itertools import combinations

def archive(i):
    return BASE/('v12/results' if i<=12 else 'EV1_receipt2/runs')
def tab(i,folder):
    return pd.read_csv(archive(i)/folder/f'{i:02}.csv',dtype={'s':str})
def ablate(i):
    f,c,names=load(i);c,order=old.canonical(c,names);bits=old.atom(c.shape[1])
    df=tab(i,'B_candidates');base=tab(i,'decisions').iloc[0];bk=(base.alg,int(base.k))
    by=old.fit(old.exact_matrix(c,bits),bk)[0]
    todo=df.query("not absolute and cluster and status=='uncertain' and reps<96")
    M=len(df[['s','alg','k']].drop_duplicates());retest={}
    for r in todo.itertuples():
        uid=(r.s,r.alg,r.k)
        if uid in retest:continue
        s=old.backmap(old.spec(r.s),order);cfg=(r.alg,r.k);y=old.fit(old.exact_matrix(c,s),cfg)[0]
        retest[uid]=dict(s=s,cfg=cfg,y=y,v=[[],[]],score=[[],[]],done=False)
    for reps in (12,32,96):
        live=[v for v in retest.values() if not v['done']]
        if not live:break
        for h,m in enumerate(('hyper','multi')):
            for j in range(len(live[0]['v'][h]),reps):
                x=old.draw(c,6321800+h*100000+j,m)
                z=old.fit(old.exact_matrix(x,bits),bk)[0]
                ar,pe,_=old.overlap(by,z);ref=np.array([ar,np.nan_to_num(pe).mean()])
                for v in live:
                    z=old.fit(old.exact_matrix(x,v['s']),v['cfg'])[0]
                    ar,pe,_=old.overlap(v['y'],z);v['v'][h].append(np.array([ar,np.nan_to_num(pe).mean()])-ref);v['score'][h].append(ar)
        for uid,v in retest.items():
            if v['done']:continue
            state,lo,_,gain=old.status(np.array(v['v']),M,reps);v.update(state=state,gain=gain,reps=reps,done=state!='uncertain')
            if reps==12:
                r=todo[(todo.s==uid[0])&(todo.alg==uid[1])&(todo.k==uid[2])].iloc[0]
                assert abs(np.mean(v['v'][0],axis=0)[0]-r.deltaH)<1e-10
    rows=[];comb=[]
    for r in df.itertuples():
        v=retest.get((r.s,r.alg,r.k))
        H,L=np.mean(v['score'],axis=1) if v else (r.H,r.M)
        checks={'C10':bool(r.absolute),'shape':bool(r.cluster),'NI':(v['state'] if v else r.status)=='NI','support':H>=.5 and L>0,
                'benefit':bool(r.geo or (v['gain'] if v else r.gain) or r.q_upper < -old.v.eps(base.q))}
        rows.append(dict(**r._asdict(),extended_R=v['reps'] if v else r.reps,extended_status=v['state'] if v else r.status,
                         extended_H=H,extended_M=L,**{'gate_'+k:b for k,b in checks.items()},reasons='|'.join(k for k,b in checks.items() if not b),
                         without_absolute=all(b for k,b in checks.items() if k!='C10')))
        for size in range(6):
            for dropped in combinations(checks,size):
                comb.append(dict(removed='+'.join(dropped) or 'none',passes=all(b for k,b in checks.items() if k not in dropped)))
    save('veto',f'{i:02}',rows);save('veto_combinations',f'{i:02}',pd.DataFrame(comb).groupby('removed').passes.agg(['sum','size']).reset_index())

def diagnostic(i):
    _,c,n=load(i);p=shares(c);canon,order=old.canonical(c,n);bits=old.atom(len(n))
    dec=tab(i,'decisions').iloc[0];bk=(dec.alg,int(dec.k));rows=tab(i,'grid').to_dict('records');change=[]
    for j in range(6):
        ix=old.panel(len(c),384) if j==0 else np.sort(np.random.default_rng(135900+j).choice(len(c),min(384,len(c)),replace=False))
        a=canon[ix];ys=dict(old.v.fit_grid(old.exact_matrix(a,bits),GRID));series=defaultdict(list)
        for h,m in enumerate(['hyper','multi']):
            for r in range(3):
                x=old.draw(a,6120300+100000*h+r,m)
                for cfg,(lab,_) in old.v.fit_grid(old.exact_matrix(x,bits),GRID):
                    series[cfg,h].append(old.overlap(ys[cfg][0],lab)[0])
        rr=[dict(z,H=np.mean(series[(z['alg'],z['k']),0]),M=np.mean(series[(z['alg'],z['k']),1])) for z in rows]
        choice,reason=setting(rr);change.append(dict(panel=j,alg=choice['alg'],k=choice['k'],H=choice['H'],M=choice['M'],reason=reason))
    assert (change[0]['alg'],change[0]['k'])==bk
    save('panels',f'{i:02}',change)
    compare=[]
    for dist,D in [('TV',old.exact_matrix(canon,bits)),('Hellinger',squareform(pdist(np.sqrt(shares(canon)),'euclidean'))/np.sqrt(2))]:
        y=old.fit(D,bk)[0];g,_=geometric(p,y);compare.append(dict(fit_metric=dist,mode='v12',k=bk[1],**g))
        if dist=='TV' and c.shape[1]==14:
            for method in ['average','complete']:
                ks=[3,8,20,50,80];z=cut_tree(linkage(squareform(D,checks=False),method=method),n_clusters=ks)
                for j,k in enumerate(ks):
                    g,_=geometric(p,z[:,j]);compare.append(dict(fit_metric=dist,mode=method,k=k,**g))
    save('alternatives',f'{i:02}',compare)

def sev():
    _,c,n=load(20);orig=old.spec(pd.read_csv(BASE/'EV1_receipt2/runs/A/20.csv').s.iloc[0])
    res=[]
    for volume in (1,2,4,16):
        for m in ('hyper','multi'):
            for j in range(32):
                x=old.draw(c*volume,1370000+j+(m=='multi')*100,m)
                q=old.losses(x,orig);r=old.reconstruct(x,orig)
                res.append(dict(volume=volume,model=m,rep=j,max_loss=q['maxloss'],reconstruction=r,passes=q['maxloss']<=.02 and r<=.02))
    save('sev','volume',res)
    origD=old.exact_matrix(c,orig);unique={}
    for path in (BASE/'EV1_receipt2/runs/A').glob('20*.csv'):
        s=pd.read_csv(path).s.iloc[0];unique[s]=unique.get(s,0)+1
    res=[]
    for s,count in unique.items():
        mask=old.spec(s);delta=np.max(np.abs(origD-old.exact_matrix(c,mask)));q=old.losses(c,mask);err=old.reconstruct(c,mask)
        res.append(dict(s=s,count=count,dim=old.coords(mask,c.shape[1]),max_diff_from_A=delta,reconstruction=err,
                        certified=q['maxloss']<=.02 and err<=.02,**q))
    save('sev','equivalence',res)
def context(i):
    _,c,names=load(i);d=c.shape[1];ix=np.sort(np.random.default_rng(134811).choice(len(c),min(256,len(c)),replace=False))
    a=c[ix];p=shares(a);n=a.sum(1);mu=p.mean(0);ref=tree(p,[3,20]);rows=[]
    for g in combinations(range(d),2):
        merged=tuple(sorted([g]+[v for v in full(d) if v[0] not in g]));z=tree(project(p,merged),[3,20])
        rows.append(dict(pair=code((g,)),risk=lossrows(p,n,g,weights(mu,g)).mean(),
           **{'ARI_'+str(k):ari(ref[k],z[k]) for k in [3,20]},
           **{'radius_'+str(k):(profile(p,z[k])[0]-profile(p,ref[k])[0]).mean() for k in [3,20]},
           **{'gap_'+str(k):(profile(p,z[k])[1]-profile(p,ref[k])[1]).mean() for k in [3,20]}))
    save('contexts',f'{i:02}',rows)
if __name__=='__main__':
    from collections import defaultdict
    sev()
    for i in range(1,21):
        context(i);ablate(i)
        if i in range(13,21):diagnostic(i)
        print(i,flush=True)
