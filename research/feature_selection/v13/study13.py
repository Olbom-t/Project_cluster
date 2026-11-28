from engine import *
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score
from concurrent.futures import ProcessPoolExecutor
import sys,time

R=ROOT/'results';R.mkdir(exist_ok=True)
def save(folder,tag,rows):
    path=R/folder;path.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(path/f'{tag}.csv',index=False)
def geometric(p,y):
    k=len(set(y));f=np.random.default_rng(97831).permutation(len(y))%8
    pooled=[];group=[]
    for j in range(k):
        ix=np.flatnonzero(y==j);a,b=np.triu_indices(len(ix),1);v=pdist(p[ix],'cityblock')*.5;pooled.append(v)
        q=np.quantile(v,.95) if len(v) else np.nan;up=np.nan
        if len(ix)>=3:
            cuts=[v[(f[ix[a]]!=h)&(f[ix[b]]!=h)] for h in range(8)]
            if all(len(z) for z in cuts):up=min(1,q+t.ppf(1-.05/k,7)*np.sqrt(7)*np.std([np.quantile(z,.95) for z in cuts]))
        group.append(dict(group=j+1,n=len(ix),q=q,upper=up))
    g=pd.DataFrame(group);v=np.concatenate(pooled);big=g.iloc[np.argmax(g.n)]
    row=dict(median=np.median(v),q90=np.quantile(v,.9),q95=np.quantile(v,.95),big=int(big.n),bigq=big.q,single=sum(g.n==1),
             sil=silhouette_score(p,y,metric='manhattan') if k>1 else np.nan)
    for lev in (5,10,15,20):
        for field,tag in [('q','O'),('upper','C')]:row[f'{tag}{lev}']=g.loc[g[field]<=lev/100+1e-12,'n'].sum()/len(p)
    return row,group
def synthetic(sc,j):
    rng=np.random.default_rng(1390000+100*sc+j);n=240; d=6
    z=rng.integers(0,3,n);N=rng.integers(90,750,n)
    if sc in (0,1):
        m=np.array([[.55,.14,.14,.17],[.16,.52,.14,.18],[.16,.13,.51,.20]])[z]
        p=np.c_[m[:,:3],m[:,3]*.2,m[:,3]*.35,m[:,3]*.45]
        if sc==1:
            rare=rng.random(n)<.12
            p[rare,3]+=p[rare,5]*.85;p[rare,5]*=.15;z=z*2+rare
    elif sc==2:
        p=rng.dirichlet(np.ones(d)*3,n);z=None
    else:
        u=rng.random(n);p=np.array([.40,.12,.10,.13,.15,.10])+u[:,None]*np.array([-.20,.12,.11,-.09,.08,-.02]);z=None
    return np.array([rng.multinomial(v,w) for v,w in zip(N,p)]),p,z
def baseline(p,blocks,method):
    d=p.shape[1];m=d-len(blocks)+1
    order=np.argsort(p.mean(0) if method=='mean' else p.var(0),kind='stable')
    return tuple(sorted([tuple(sorted(order[:m]))]+[(j,) for j in order[m:]]))
def decode(code):
    return tuple(tuple(j for j in range(32) if (int(mask)>>j)&1) for mask in code.split('.'))
def min_groups(L,E):
    B=L+2*E/.95
    return int(np.ceil(2*L*L/(B+np.sqrt(B*B+8*L*L))))

def experiment(job):
    i,sc,j=job;start=time.monotonic()
    if sc is None:
        f,c,names=load(i);tag=f'{i:02}';latent=z=None
    else:
        c,latent,z=synthetic(sc,j);tag=f'S{sc}_{j:02}';names=list(map(str,range(c.shape[1])))
    p=shares(c);info,y,by,shape,st,path,pairs=run(c);s=decode(info['candidate']);bk=info['base_k']
    selected=decode(info['selected']);rows=[]
    methods={'13D':(y,selected),'full':(by[bk],full(c.shape[1]))}
    for method in ('candidate','mean','variance'):
        bs=s if method=='candidate' else baseline(p,s,method)
        labs=tree(project(p,bs));k=choose(p,labs);methods[method]=(labs[k],bs)
    for method,(lab,bs) in methods.items():
        g,groups=geometric(p,lab)
        row=dict(method=method,s=code(bs),dim=len(bs)-1,k=len(set(lab)),ari_full=ari(lab,by[bk]),**g)
        if latent is not None:
            q=project(latent,bs)
            row.update(latent_maxloss=(pdist(latent,'cityblock')*.5-pdist(q,'cityblock')*.5).max(),truth_ARI=ari(z,lab) if z is not None else np.nan)
            xhat=p.copy()
            for block in bs:
                w=weights(p.mean(0),block);xhat[:,block]=p[:,block].sum(1)[:,None]*w
            row['true_risk_change']=(((xhat-latent)**2-(p-latent)**2).sum(1)).mean()
        rows.append(row)
        if method=='13D':save('groups',tag,groups)
    save('method',tag,rows)
    if sc is None:
        f=f.copy();f['label']=y+1;save('labels',tag,f)
        save('attributes',tag,[dict(position=j+1,name=v,variance=p[:,j].var(),model_noise=np.mean(p[:,j]*(1-p[:,j])/np.maximum(c.sum(1)-1,1)),block=next(code((g,)) for g in selected if j in g)) for j,v in enumerate(names)])
        for k,v in by.items():
            g,_=geometric(p,v);save('scales',tag+'_'+str(k),[dict(k=k,**g)])
        dist=pdist(p,'cityblock')*.5; n=len(p);L=int(np.ceil(.9*n))
        save('bounds',tag,[dict(level=lev,edges=int((dist<=lev+1e-12).sum()),min_k=min_groups(L,int((dist<=lev+1e-12).sum())),
            coverage_upper80=min(1,(80+np.sqrt(80**2+8*80*((dist<=lev+1e-12).sum()/.95+80)))/2/n)) for lev in [.05,.10,.15,.20]])
    save('choice',tag,[info]);save('riskpath',tag,[dict(s=a,change=b) for a,b in path])
    save('pairs',tag,[dict(pair=a,delta=b) for a,b in pairs]);save('shape',tag,shape);save('inner',tag,st)
    outcomes=[]
    # Independent fresh draws; feature screening and resolution are rerun on each.
    for model in ('H','M'):
        for l in range(16 if sc is None else 4):
            seed=1340000+10000*i+(model=='M')*100+l
            x=draw(c,seed,model);a,zy,base,*_=run(x)
            outcomes.append(dict(model=model,seed=seed,rep=l,selected=a['selected'],dim=a['dim'],k=a['k'],ARI=ari(y,zy),same_set=a['selected']==info['selected'],same_k=a['k']==info['k'],base_ARI=ari(by[bk],base[a['base_k']]),fixed_ARI=ari(by[bk],base[bk])))
    save('outer',tag,outcomes);save('time',tag,[dict(seconds=time.monotonic()-start)])
    print(tag,flush=True)
if __name__=='__main__':
    jobs=[(i,None,0) for i in range(1,21)]+[(100+12*k+j,k,j) for k in range(4) for j in range(12)]
    with ProcessPoolExecutor(2) as ex:list(ex.map(experiment,jobs))
