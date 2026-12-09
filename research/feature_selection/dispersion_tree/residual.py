"""Binary MDL splits with separate noise-limited residual scales."""
import numpy as np
from scipy.special import ndtr,entr

def h(p):
    return entr(p)+entr(1-p)

def spectrum(z):
    centered=z-z.mean(axis=0)
    return np.linalg.eigh(centered.T@centered)

def midpoint(values,j):
    return (values[j-1]+values[j])/2

def cost(n,sse,noise,r):
    sse=max(0.,sse)
    u=max(sse/(n*r),noise/n)
    return (n*r*np.log(u)+sse/u)/2

def candidate(node_z,counts):
    m,d=node_z.shape
    r=d-1
    w,V=spectrum(node_z)
    blocks=min(8,m)
    folds=np.random.default_rng(97831).permutation(m)%blocks
    spectra=[spectrum(node_z[folds!=b]) for b in range(blocks)]
    vnoise=1/(4*counts)
    parent=cost(m,w.sum(),vnoise.sum(),r)
    quantiles=np.arange(1,np.ceil(np.sqrt(m)))/np.ceil(np.sqrt(m))
    ranks=np.unique(np.rint(quantiles*m).astype(int))
    best=None
    B=0
    for axis in range(1,min(2,r)+1):
        if w[-axis]<=np.finfo(float).eps*w[-1]:continue
        v=V[:,-axis].copy()
        v*=np.sign(v[np.argmax(abs(v))])
        s=node_z@v
        order=np.argsort(s,kind='stable')
        so=s[order]
        cuts=ranks[(ranks>=2)&(ranks<=m-2)]
        cuts=cuts[so[cuts-1]<so[cuts]]
        if not len(cuts):continue
        projections=[]; sorted_folds=[]
        for b,(wb,Vb) in enumerate(spectra):
            if wb[-axis]<=np.finfo(float).eps*wb[-1]:break
            vb=Vb[:,-axis]
            sb=(node_z@vb)*(1 if v@vb>=0 else -1)
            projections.append(sb)
            sorted_folds.append(np.sort(sb[folds!=b]))
        if len(projections)!=blocks:continue
        projections=np.array(projections)
        points=node_z[order]-node_z.mean(0)
        sums=points.cumsum(0); sq=(points*points).sum(1).cumsum()
        noise=vnoise[order].cumsum()
        sampling=np.maximum(0,1-s*s)*vnoise
        B+=len(cuts)
        for j in cuts:
            n2=m-j
            ssel=sq[j-1]-sums[j-1]@sums[j-1]/j
            sr=sums[-1]-sums[j-1]
            sser=sq[-1]-sq[j-1]-sr@sr/n2
            geo=parent-cost(j,ssel,noise[j-1],r)-cost(n2,sser,noise[-1]-noise[j-1],r)
            t=midpoint(so,j)
            tb=[midpoint(vals,np.clip(round(j*len(vals)/m),1,len(vals)-1)) for vals in sorted_folds]
            var=sampling+(blocks-1)*(projections-np.asarray(tb)[:,None]).var(0)
            instability=h(ndtr(-abs(s-t)/np.sqrt(np.maximum(var,np.finfo(float).tiny)))).sum()
            labels=m*h(j/m)
            score=geo-labels-(d+1)*np.log(m)/2-instability
            if best is None or score>best[0]:
                best=(score,order,j,v,t,dict(geometry=geo,labels_cost=labels,bic=(d+1)*np.log(m)/2,noise=instability,axis=axis))
    if best is None:return None
    score,order,j,v,t,record=best
    record.update(candidates=B,search_cost=np.log(B),gain=score-np.log(B))
    return order,j,v,t,record

def fit(x,F):
    n=x.sum(1)
    if np.any(n<=0) or np.any(x<0) or F.shape!=(len(n),len(n)):
        raise ValueError('Expected vote counts and matching TV distances')
    z=np.sqrt((x+.5)/(n[:,None]+x.shape[1]/2))
    y=np.empty(len(x),int)
    stack=[('R',np.arange(len(n)))];nodes=[];k=0
    while stack:
        path,ix=stack.pop()
        rec=dict(path=path,size=len(ix));nodes.append(rec)
        if len(ix)>=4:
            a,b=np.triu_indices(len(ix),1)
            rec['q95']=np.quantile(F[ix[a],ix[b]],.95)
            del a,b
            if rec['q95']>.10:
                opt=candidate(z[ix],n[ix])
                if opt is not None:
                    order,j,v,t,score=opt
                    rec.update(score)
                    if rec['gain']>0:
                        rec.update(direction=v.tolist(),threshold=float(t))
                        stack.extend([(path+'1',ix[order[j:]]),(path+'0',ix[order[:j]])])
                        continue
        rec['label']=k;y[ix]=k;k+=1
    return y,nodes
