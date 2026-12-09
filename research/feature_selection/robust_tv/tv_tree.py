"""Description-length tree on Hellinger projections with full-TV residuals."""
import numpy as np
from scipy.special import entr,ndtr

def h(p):
    return entr(p)+entr(1-p)

def fit(x,F):
    n,d=x.shape
    totals=x.sum(1)
    if np.any(totals<=0) or np.any(x<0) or F.shape!=(n,n):
        raise ValueError('Expected vote counts and matching full TV')
    p=x/totals[:,None]
    z=np.sqrt((x+.5)/(totals[:,None]+d/2))
    minsize=max(d+1,int(np.ceil(np.sqrt(n))))
    stack=[('R',np.arange(n))]
    y=np.empty(n,int)
    nodes=[]
    k=0
    while stack:
        path,ix=stack.pop()
        m=len(ix)
        node=dict(path=path,size=m)
        nodes.append(node)
        best=None
        if m>=2*minsize:
            a,b=np.triu_indices(m,1)
            node['q95']=float(np.quantile(F[ix[a],ix[b]],.95))
            del a,b
            if node['q95']>.10:
                u=z[ix]-z[ix].mean(0)
                eig,V=np.linalg.eigh(u.T@u)
                ballot=p[ix]
                s0=np.abs(ballot-ballot.mean(0)).sum()
                resolution=int(np.ceil(np.sqrt(m)))
                ranks=np.unique(np.rint(np.arange(1,resolution)*m/resolution).astype(int))
                ranks=ranks[(ranks>=minsize)&(m-ranks>=minsize)]
                trials=0
                for direction in V[:,eig>=eig.mean()].T:
                    v=direction*np.sign(direction[np.argmax(abs(direction))])
                    s=z[ix]@v
                    order=np.argsort(s,kind='stable')
                    so=s[order]
                    points=ballot[order]
                    sigma=np.sqrt(np.maximum(1-so*so,1e-16)/(4*totals[ix[order]]))
                    for j in ranks[so[ranks-1]<so[ranks]]:
                        trials+=1
                        t=(so[j-1]+so[j])/2
                        l,r=points[:j],points[j:]
                        residual=np.abs(l-l.mean(0)).sum()+np.abs(r-r.mean(0)).sum()
                        uncertainty=h(ndtr(-abs(so-t)/sigma)).sum()
                        gain=-m*d*np.log(max(residual/s0,np.finfo(float).eps))-m*h(j/m)-d*np.log(m)/2-uncertainty
                        if best is None or gain>best[0]:
                            best=(gain,order,j,v,t)
                node.update(candidates=trials)
        if best is not None:
            gain,order,j,v,t=best
            node['gain']=float(gain-np.log(trials))
            if node['gain']>0:
                node.update(axis=v.tolist(),threshold=float(t))
                stack.extend([(path+'1',ix[order[j:]]),(path+'0',ix[order[:j]])])
                continue
        node['label']=k
        y[ix]=k
        k+=1
    return y,nodes

def cut(y,nodes,k):
    bypath={r['path']:r for r in nodes}
    paths={'R'}
    while len(paths)<k:
        path=min((p for p in paths if 'label' not in bypath[p]),key=lambda p:(-bypath[p]['size'],p))
        paths.remove(path)
        paths.update([path+'0',path+'1'])
    labels=np.empty(y.max()+1,int)
    for r in nodes:
        if 'label' in r:
            labels[r['label']]=next(i for i,p in enumerate(sorted(paths)) if r['path'].startswith(p))
    return labels[y]
