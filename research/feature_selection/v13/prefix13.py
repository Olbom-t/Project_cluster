"""13.1-D: controlled replacement of last-prefix nomination by the entire nested path."""
from engine import *
from study13 import geometric,decode,save,baseline,synthetic
from concurrent.futures import ProcessPoolExecutor

def selection(c):
    p=shares(c);n=c.sum(1);base=full(c.shape[1]);_,_,hist,_=search(c)
    perm=np.random.default_rng(130031).permutation(len(c));tr,va=np.array_split(perm,2)
    tr=tr[n[tr]>1];va=va[n[va]>1]
    by=tree(p);bk=choose(p,by);M=len(hist);records=[];base_draws={}
    for name,_ in reversed(hist):
        s=decode(name);mu=p[tr].mean(0)
        vals=sum(lossrows(p[va],n[va],g,weights(mu,g)) for g in s if len(g)>1)
        hi=bound(vals,alpha=.05/M);risk=float(vals.mean())
        tail,mx=distort(p,s)
        cy=tree(project(p,s));ck=choose(p,cy);reasons=[];rec=dict(s=name,k=ck,risk=risk,risk_upper=hi,tail=tail,maxloss=mx)
        if hi>=0:reasons.append('risk')
        if tail>.01:reasons.append('TV99')
        for k in SCALES:
            b,g=profile(p,by[k]);a,h=profile(p,cy[k]);u=bound(a-b,alpha=.05/M);l=bound(h-g,False,.05/M)
            rec.update({f'radius_upper{k}':u,f'margin_lower{k}':l})
            if u>.01 or l<-.02:reasons.append('shape'+str(k))
        if not reasons:
            for m in ('H','M'):
                delta=[]
                for j in range(8):
                    if (m,j) not in base_draws:
                        x=shares(draw(c,130400+100*j+(m=='M'),m));v=tree(x)
                        base_draws[m,j]=x,v,choose(x,v)
                    x,v,kb=base_draws[m,j];w=tree(project(x,s));kw=choose(x,w)
                    delta.append([ari(cy[k],w[k])-ari(by[k],v[k]) for k in SCALES]+[ari(cy[ck],w[kw])-ari(by[bk],v[kb])])
                for scale,vec in zip(['3','20','adaptive'],np.array(delta).T):
                    rec['mean_'+m+scale]=vec.mean();rec['lower_'+m+scale]=bound(vec,False,.05/M)
                    if rec['lower_'+m+scale]<-.02:reasons.append('ARI'+m+scale)
        rec['reason']='|'.join(reasons) or 'accepted';records.append(rec)
        if not reasons:return s,ck,cy[ck],records
    return base,bk,by[bk],records

def sample(sc,j):
    if sc<4:return synthetic(sc,j+1000)
    rng=np.random.default_rng(1498000+j);n=240;z=rng.integers(0,3,n);N=rng.integers(500,1100,n)
    centers=np.array([[.68,.16,.13,.03],[.15,.68,.14,.03],[.16,.14,.67,.03]])
    p0=centers[z];p=np.c_[p0[:,:3],p0[:,3]*.2,p0[:,3]*.35,p0[:,3]*.45]
    return np.stack([rng.multinomial(v,a) for v,a in zip(N,p)]),p,z
def work(tup):
    i,sc,j=tup
    if sc is None:
        f,c,names=load(i);tag=f'{i:02}';latent=z=None
    else:
        c,latent,z=sample(sc,j);tag=f'S{sc}_{j:02}'
    p=shares(c);s,k,y,records=selection(c);dim=len(s)-1
    save('prefix_gates',tag,records)
    if sc is None:
        f=f.copy();f['label']=y+1;save('prefix_labels',tag,f)
    g,grp=geometric(p,y);save('prefix_groups',tag,grp)
    save('prefix_result',tag,[dict(s=code(s),k=k,dim=dim,**g)])
    comp=[]
    # A size-matched comparator is evaluated even when deployment returns full.
    nominal=decode(records[0]['s']) if records else s
    for method,bs in [('13.1',s),('full',full(c.shape[1])),('mean',baseline(p,nominal,'mean')),('variance',baseline(p,nominal,'variance'))]:
        yy=tree(project(p,bs));kk=choose(p,yy)
        a,_=geometric(p,yy[kk]);row=dict(method=method,s=code(bs),dim=len(bs)-1,k=kk,**a)
        if latent is not None:
            xx=project(latent,bs);row['true_maxloss']=(pdist(latent,'cityblock')-pdist(xx,'cityblock')).max()/2
            row['truth_ARI']=ari(z,yy[kk]) if z is not None else np.nan
        comp.append(row)
    save('prefix_compare',tag,comp)
    if latent is not None:
        # Out-of-sample predictive evaluation across all initial pair interventions.
        perm=np.random.default_rng(130031).permutation(len(c));tr,va=np.array_split(perm,2);mu=p[tr].mean(0);pred=[]
        for a in range(c.shape[1]):
            for b in range(a+1,c.shape[1]):
                block=(a,b);w=weights(mu,block);sub=p[va][:,block];target=latent[va][:,block]
                true=np.mean(np.sum((sub.sum(1)[:,None]*w-target)**2-(sub-target)**2,1))
                pred.append(dict(pair=code((block,)),prediction=lossrows(p[va],c[va].sum(1),block,w).mean(),true=true,
                                 variance=sub.var(0).sum(),noise=np.mean((sub*(1-sub)).sum(1)/(c[va].sum(1)-1))))
        save('predict',tag,pred)
    outer=[]
    for m in ('H','M'):
        for b in range(16 if sc is None else 4):
            seed=(1340000 if sc is None else 1560000)+10000*i+100*(m=='M')+b
            new=draw(c,seed,m);s1,k1,y1,_=selection(new)
            outer.append(dict(model=m,rep=b,ARI=ari(y,y1),s=code(s1),k=k1,same_set=s1==s,same_k=k1==k))
    save('prefix_outer',tag,outer);print(tag,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:list(ex.map(work,[(i,None,0) for i in range(1,21)]+[(100+12*k+j,k,j) for k in range(5) for j in range(12)]))
