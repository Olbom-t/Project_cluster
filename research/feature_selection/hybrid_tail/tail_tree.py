"""Tail-sensitive refinement of a freshly fitted Hellinger tree."""
import numpy as np
from scipy.special import ndtr
from scipy.stats import t

def crossing_risk(a,z,n,eig,V,j):
    v=V[:,j]
    gap=eig[j]-eig
    keep=np.arange(len(v))!=j
    if np.any(abs(gap[keep])<=np.finfo(float).eps*max(eig[-1],1)*len(v)):
        return None
    b=(a@V[:,keep]/gap[keep])@V[:,keep].T
    f=a@v
    d=len(v)
    # For i, the gradient wrt l = delta_il*v + T_l @ [1,b_i]/m.
    T=np.empty((len(a),d,d+1))
    T[:,:,0]=-v
    T[:,:,1:]=f[:,None,None]*np.eye(d)+v[None,:,None]*a[:,None,:]
    covT=(T-z[:,:,None]*np.einsum('mi,mij->mj',z,T)[:,None,:])/(4*n[:,None,None])
    H=np.column_stack([np.ones(len(a)),b])
    K=np.einsum('mdi,mdj->ij',T,covT,optimize=True)/len(a)**2
    var=(1-(z@v)**2)/(4*n)+np.einsum('mi,ij,mj->m',H,K,H)
    var+=2*np.einsum('d,mdj,mj->m',v,covT,H)/len(a)
    return ndtr(-abs(f)/np.sqrt(np.maximum(var,np.finfo(float).tiny)))

def tail(dist):
    # Input in increasing order; no re-sorting between candidates or folds.
    n=len(dist)
    u=.95*(n-1)
    j=int(u)
    return np.array([dist[j]+(u-j)*(dist[min(j+1,n-1)]-dist[j]),
                     dist[-int(np.ceil(.05*n)):].mean()])

def contrast(dist,l,r,keep,ref):
    left=dist[keep & l]; right=dist[keep & r]
    if not len(left) or not len(right):return None
    worst=np.maximum(tail(left),tail(right))
    return np.array([ref[0]-tail(dist[keep&(l|r)])[0],ref[0]-worst[0],ref[1]-worst[1]])

def refine(x,F,base,tree):
    totals=x.sum(1)
    z=np.sqrt((x+.5)/(totals[:,None]+x.shape[1]/2))
    nodes=[r.copy() for r in tree if 'label' not in r]
    stack=[(r['path'],np.flatnonzero(base==r['label'])) for r in reversed(tree) if 'label' in r]
    y=np.empty(len(x),int)
    audit=[]
    k=0
    while stack:
        path,ix=stack.pop()
        m=len(ix)
        node=dict(path=path,size=m)
        nodes.append(node)
        best=None
        if m>=4:
            ia,ib=np.triu_indices(m,1)
            dist=F[ix[ia],ix[ib]]
            order=np.argsort(dist)
            ia,ib,dist=ia[order],ib[order],dist[order]
            parent=tail(dist)
            node.update(q95=parent[0],es=parent[1])
            if parent[0]>.10 and m>=8:
                a=z[ix]-z[ix].mean(0)
                eig,V=np.linalg.eigh(a.T@a/m)
                axes=np.flatnonzero(eig>=eig.mean())[::-1]
                critical=t.ppf(1-.05/(3*len(axes)),7)
                slack=min(.01,.1*max(.05,parent[0]))
                target=np.array([.01,-slack,-slack])
                block=np.random.default_rng(97831).permutation(m)%8
                full=np.ones(len(dist),bool)
                folds=[(block[ia]!=h)&(block[ib]!=h) for h in range(8)]
                refs=[tail(dist[mask]) for mask in folds]
                for j in axes:
                    v=V[:,j].copy()
                    orientation=np.sign(v[np.argmax(abs(v))])
                    v*=orientation
                    side=a@v>0
                    record=dict(path=path,size=m,axis=int(j),small=min(sum(side),sum(~side)))
                    audit.append(record)
                    if record['small']<2:
                        record['decision']='size';continue
                    l=~(side[ia]|side[ib]);r=side[ia]&side[ib]
                    point=contrast(dist,l,r,full,parent)
                    record.update(dq=point[0],dworst=point[1],des=point[2])
                    if np.any(point<target):
                        record['decision']='tail_point';continue
                    risk=crossing_risk(a,z[ix],totals[ix],eig,V,j)
                    if risk is None:
                        record['decision']='tied_axis';continue
                    record['risk']=max(risk[side].mean(),risk[~side].mean())
                    within=F[np.ix_(ix,ix)]
                    def nonpos(mask):
                        ids=np.flatnonzero(mask)
                        own=within[np.ix_(ids,ids)].sum(1)/(len(ids)-1)
                        rival=within[np.ix_(ids,np.flatnonzero(~mask))].mean(1)
                        return (rival<=own).mean()
                    record['nonpositive']=max(nonpos(side),nonpos(~side))
                    if max(record['risk'],record['nonpositive'])>.15:
                        record['decision']='assignment';continue
                    samples=[contrast(dist,l,r,mask,ref) for mask,ref in zip(folds,refs)]
                    if any(s is None for s in samples):
                        record['decision']='undefined';continue
                    lower=point-critical*np.sqrt(7)*np.std(samples,axis=0)
                    record.update(lower_q=lower[0],lower_worst=lower[1],lower_es=lower[2])
                    if np.any(lower<target):
                        record['decision']='tail_uncertainty';continue
                    record['decision']='eligible'
                    rank=(lower[0],point[1],-int(j))
                    if best is None or rank>best[0]:
                        best=(rank,v,side,record)
        if best is None:
            node['label']=k;y[ix]=k;k+=1
        else:
            _,v,side,rec=best
            rec['decision']='split'
            node.update(axis=v.tolist(),threshold=float(z[ix].mean(0)@v))
            stack.extend([(path+'1',ix[side]),(path+'0',ix[~side])])
    return y,nodes,audit
