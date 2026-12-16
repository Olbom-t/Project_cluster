"""Descriptive audit only. No fits or sampling. Distances and votes in percentage points."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import pdist,cdist,squareform
from scipy.optimize import linear_sum_assignment
from itertools import combinations
P=Path(__file__).resolve().parent
A=P.parent/'hellinger_all'
R=P/'results';R.mkdir(exist_ok=True)
party=['КПРФ','Зелёные','ЛДПР','Новые люди','ЕР','СРЗП','Яблоко','Роста','РПСС','Ком. России','Гр. платф.','Зел. альт.','Родина','Пенсионеры']
def tv(x,y):return np.abs(x-y).sum(axis=-1)/2
def quant(x,p):return np.quantile(x,p) if len(x) else np.nan
def stats(v,pref):
    return {pref+h:f for h,f in zip(['mean','median','q90','q95','max'],[v.mean(),*np.quantile(v,[.5,.9,.95]),v.max()])}
def cover(v,pre='c'):
    return {pre+str(t):np.mean(v<=t+1e-10) for t in (5,10,15,20)}
def contrib(x):
    # contribution by party to mean pair TV, including diagonal
    n=len(x)
    return ((2*np.arange(n)+1-n)@np.sort(x,axis=0))/(n*n)
def gmd(a,b):
    # E|a-b|, all cross pairs, component-wise
    out=[]
    for x,y in zip(a.T,b.T):
        z=np.sort(y);s=np.r_[0,z.cumsum()];h=z.searchsorted(x)
        out.append(np.mean((2*h-len(y))*x+s[-1]-2*s[h])/len(y)/2)
    return np.array(out)
def bound(w,n):
    # necessary replacements at unchanged size, to have linear Q95 <=10
    bad=(w>10+1e-10)
    excess=int(bad.sum())-int(np.ceil(len(w)*.05))
    if excess<=0:return 0
    deg=np.sort(squareform(bad).sum(axis=1))[::-1]
    return int(np.searchsorted(np.cumsum(deg),excess)+1)
def match(y,z,x):
    n=np.bincount(y);m=np.bincount(z)
    tab=np.bincount(y*len(m)+z,minlength=len(n)*len(m)).reshape(len(n),-1)
    J=tab/(n[:,None]+m-tab)
    a,b=linear_sum_assignment(-J)
    centers=np.full((len(n),14),np.nan); score=np.zeros(len(n))
    for j,k in zip(a,b):
        if tab[j,k]>0:
            centers[j]=x[z==k].mean(0);score[j]=J[j,k]
    return centers,score
def ordergap(a,b):
    # Threshold rule A if score high. Minimum class-balanced error, ties kept.
    x=np.unique(np.r_[a,b])
    fa=np.searchsorted(np.sort(a),x,side='right')/len(a)
    fb=np.searchsorted(np.sort(b),x,side='right')/len(b)
    return max(0,(1-np.max(fb-fa))/2)
def part(x,y,tag,i,region,allc,orig,rep,info,ties):
    n=len(x);size=np.bincount(y);k=len(size)
    S=[np.flatnonzero(y==h) for h in range(k)]
    C=np.stack([x[ix].mean(0) for ix in S])
    D=cdist(x,C,'cityblock')/2;rad=D[np.arange(n),y]
    own=D.copy();own[np.arange(n),y]=np.inf
    alt=own.min(1);loo=rad*size[y]/np.maximum(size[y]-1,1)
    loo[size[y]==1]=np.nan
    er=np.abs(x[:,4]-C[y,4])
    rest=(np.abs(x-C[y]).mean(0))
    total=allc.sum();wk=np.zeros(14);pooled=[];med=np.zeros(n);inside=0
    if tag==4:
        gap=cdist(C,C,'cityblock')/2;np.fill_diagonal(gap,np.inf)
        near=gap.argmin(1)
        matched,js=map(np.array,zip(*(match(y,z,x) for z in rep)))
        dr=tv(matched,C);pairs={}
        for h,l in combinations(range(k),2):
            ax=C[h]>C[l]
            a=x[S[h]][:,ax].sum(1);b=x[S[l]][:,ax].sum(1)
            assert np.isclose(a.mean()-b.mean(),gap[h,l])
            ds=matched[:,h,ax].sum(1)-matched[:,l,ax].sum(1)
            diff=C[h]-C[l]
            rec=dict(id=i,g=h+1,g2=l+1,n=size[h],n2=size[l],adj=int(near[h]==l or near[l]==h),
                distance=gap[h,l],delta_er=diff[4],rise=party[diff.argmax()],risepp=diff.max(),fall=party[diff.argmin()],fallpp=diff.min(),
                positive=' + '.join(np.array(party)[ax]),a05=np.quantile(a,.05),a95=np.quantile(a,.95),
                b05=np.quantile(b,.05),b95=np.quantile(b,.95),central=np.quantile(a,.05)-np.quantile(b,.95),
                sep=a.min()-b.max(),error=ordergap(a,b),equal_er=ordergap(x[S[h],4],x[S[l],4]) if diff[4]>=0 else ordergap(x[S[l],4],x[S[h],4]),
                clash=.5*((D[S[h],h]>=D[S[h],l]-1e-10).mean()+(D[S[l],l]>=D[S[l],h]-1e-10).mean()),
                match8=np.isfinite(ds).sum(),order8=(ds>1e-10).sum(),
                orderH=(ds[:4]>1e-10).sum(),orderM=(ds[4:]>1e-10).sum(),worst_gap=np.nanmin(ds) if np.isfinite(ds).any() else np.nan)
            pairs[h,l]=rec;relations.append(rec)
        # descriptive association, unchanged original labels
        for line,uid,label,dist,err,second in zip(info.source_line,info.uik,y,rad,loo,alt):
            individual.append((i,line,uid,label+1,dist,err,second-dist))
    for h,idx in enumerate(S):
        u=x[idx];m=len(u);w=pdist(u,'cityblock')*.5
        a=contrib(u);wk+=m/n*a
        assert np.isclose(a.sum(),2*w.sum()/m**2)
        pooled.append(w);inside+=m*(m-1)//2
        md=squareform(w).sum(1).argmin()
        med[idx]=tv(u,u[md])
        if tag!=4:continue
        r=rad[idx];delta=u-C[h]
        var,V=np.linalg.eigh(delta.T@delta)
        var=var[::-1].clip(min=0);V=V[:,::-1]
        V*=np.where(V[np.abs(V).argmax(0),np.arange(14)]<0,-1,1)
        F=var/var.sum() if var.sum()>1e-15 else np.full(14,np.nan)
        V[:,var<1e-12]=np.nan
        residual=delta-(delta@V[:,0:1])@V[:,0:1].T
        ar=a.sum();b=(m/n)*(2*gmd(u,x)-a-allc)
        t=m//20
        mid=np.argsort(r,kind='stable')[:m-t]
        wm=pdist(u[mid],'cityblock')*.5 if t else np.array([])
        j=near[h];rel=pairs[min(j,h),max(j,h)]
        origrow=orig.loc[h+1]
        assert origrow.n==m and np.isclose(origrow.q*100,np.quantile(w,.95))
        row=dict(id=i,g=h+1,n=m,weight=m/n,er=C[h,4],pair_mean=w.mean(),pair_p50=np.median(w),pair_q95=np.quantile(w,.95),
            **stats(r,'r_'),**cover(r),**stats(med[idx],'m_'),line=info.source_line.iloc[idx[md]],uik=info.uik.iloc[idx[md]],
            **cover(med[idx],'mc'),loo10=np.mean(loo[idx]<=10+1e-10),ratio=w.mean()/(total*n/(n-1)),
            between=b.sum()/total,within=m/n*ar/total,pc1=F[0],pc2=F[1],
            positive1=party[V[:,0].argmax()] if np.isfinite(V[0,0]) else 'NA',negative1=party[V[:,0].argmin()] if np.isfinite(V[0,0]) else 'NA',
            residual=np.abs(residual).sum()/(2*m*r.mean()) if r.mean()>1e-12 else np.nan,
            top=party[a.argmax()] if ar>1e-12 else 'NA',fraction=max(a)/ar if ar>1e-12 else np.nan,
            er_share=a[4]/ar if ar>1e-12 else np.nan,er_kprf=(a[4]+a[0])/ar if ar>1e-12 else np.nan,
            over10=(w>10+1e-10).mean(),tail=t,core95=quant(wm,.95),minchanges=bound(w,m),
            nearest=j+1,distance=gap[h,j],central=rel['central'],error=rel['error'],order8=rel['order8'],
            closer=(r>=alt[idx]-1e-10).mean(),near10=np.mean(r<=10+1e-10),
            c10protected=origrow.c10,rel=origrow.reliable)
        for k0,sel in [('H',slice(4)),('M',slice(4,8))]:
            ds=dr[sel,h]
            row.update({'matched'+k0:np.isfinite(ds).sum(),'overlap'+k0:js[sel,h].mean(),
                        'drift'+k0:np.nanmean(ds) if np.isfinite(ds).any() else np.nan})
        groups.append(row)
        for f in range(14):
            mn,q5,p50,q95,mx=np.quantile(u[:,f],[0,.05,.5,.95,1])
            parties.append(dict(id=i,g=h+1,n=m,pos=f+1,party=party[f],mean=C[h,f],medoid=u[md,f],low=mn,p05=q5,p50=p50,p95=q95,high=mx,
                part=a[f]*m/(m-1),fraction=a[f]/ar if ar>1e-12 else np.nan,load1=V[f,0],load2=V[f,1]))
    for f in range(14):
        effects.append(dict(id=i,v=tag,party=party[f],pos=f+1,mae=rest[f],explained=1-wk[f]/allc[f] if allc[f] else np.nan))
    pool=np.concatenate(pooled);no_single=size[y]>1
    summary.append(dict(id=i,region=region,v=tag,n=n,k=k,minimum=min(size),maximum=max(size),single=(size==1).sum(),ties=ties,
       **stats(rad,'r_'),**cover(rad),**stats(med,'m_'),**cover(med,'mc'),loo_mean=np.nanmean(loo),loo10=(loo<=10+1e-10).mean(),
       pair_mean=pool.mean(),pair_q95=np.quantile(pool,.95),worst=max(np.quantile(v,.95) for v in pooled if len(v)),
       pair10=(pool<=10+1e-10).mean(),pair15=(pool<=15+1e-10).mean(),pair20=(pool<=20+1e-10).mean(),
       total=total*n/(n-1),within=wk.sum(),explained=1-wk.sum()/total,extra=1-(wk.sum()-wk[4])/(total-allc[4]),
       er_abs=er.mean(),other=(rad-er/2).mean(),excess=(rad-er).mean(),closer=(rad>=alt-1e-10).mean(),own=n-no_single.sum()))
    if tag==4:
        assert np.isclose(sum(g['between'] for g in groups if g['id']==i),summary[-1]['explained'])
        assert np.isclose(sum(g['within'] for g in groups if g['id']==i),1-summary[-1]['explained'])
if __name__=='__main__':
    summary=[];groups=[];parties=[];relations=[];effects=[];individual=[]
    src=pd.read_csv(A/'results/summary.csv').query("type=='Дума'")
    for i in src.id.unique():
        path=A/str(i)
        df=pd.read_csv(path/'input.csv')
        assert 'ЕДИНАЯ РОССИЯ' in df.columns[6]
        x=df.iloc[:,2:].to_numpy(dtype=float);x=x/x.sum(1,keepdims=True)*100
        pop=contrib(x);yy=np.load(path/'run0.npz')['ys']
        rep=[np.load(path/f'run{j}.npz')['ys'][3] for j in range(1,9)]
        ref=pd.read_csv(path/'groups.csv').query('v==4').set_index('group')
        sizes=np.bincount(yy[3]);ordered=np.argsort([x[yy[3]==h,4].mean() for h in range(len(sizes))],kind='stable')
        ix=np.lexsort((df.source_line,x[:,4]));control=np.empty_like(yy[3]);control[ix]=np.repeat(ordered,sizes[ordered])
        ties=np.count_nonzero((np.diff(x[ix,4])==0)&(np.diff(control[ix])!=0))
        assert np.array_equal(np.bincount(control),sizes)
        for v in (4,0,1,2):
            part(x,control if v==0 else yy[v-1],v,i,src[src.id==i].region.iloc[0],pop,ref,rep,df,ties if v==0 else np.nan)
            if v:
                old=src[(src.id==i)&(src.v==v)].iloc[0]
                assert np.isclose(old.q*100,summary[-1]['pair_q95']) and np.isclose(old.worst*100,summary[-1]['worst'])
    assert len(groups)==62 and len(individual)==22182
    for name,obj in [('campaigns',summary),('groups',groups),('parties',parties),('neighbors',relations),('effects',effects)]:
        pd.DataFrame(obj).to_csv(R/(name+'.csv'),index=False)
    pd.DataFrame(individual,columns='id source_line uik g radius loo gap'.split()).to_csv(R/'uik.csv.gz',index=False,float_format='%.9g')
