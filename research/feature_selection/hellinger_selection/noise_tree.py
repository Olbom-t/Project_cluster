"""Noise-aware binary partitions of square-root vote profiles."""
import numpy as np
from scipy.special import ndtr, entr

def entropy(p):
    return entr(p)+entr(1-p)

def fit(counts):
    x=np.asarray(counts)
    if x.ndim!=2 or len(x)==0 or x.shape[1]<2 or not np.isfinite(x).all() or (x<0).any():
        raise ValueError('Expected finite nonnegative vote counts')
    n=x.sum(1)
    if (n<=0).any():
        raise ValueError('Empty vote profile')
    d=x.shape[1]
    z=np.sqrt((x+.5)/(n[:,None]+d/2))
    labels=np.empty(len(x),dtype=int)
    nodes=[]
    stack=[('R',np.arange(len(x)))]
    k=0
    while stack:
        path,ix=stack.pop()
        m=len(ix)
        node={'path':path,'size':m}
        nodes.append(node)
        if m>=4:
            centered=z[ix]-z[ix].mean(0)
            scatter=centered.T@centered
            s0=np.trace(scatter)
            v=np.linalg.eigh(scatter)[1][:,-1]
            v*=np.sign(v[np.argmax(abs(v))])
            s=z[ix]@v
            order=np.argsort(s,kind='stable')
            cut=np.arange(2,m-1)
            cut=cut[s[order[cut-1]]<s[order[cut]]]
            if s0>0 and len(cut):
                sums=np.cumsum(centered[order],axis=0)[cut-1]
                reduction=(sums*sums).sum(1)*m/(cut*(m-cut))
                best=np.argmax(reduction)
                j=cut[best]
                t=(s[order[j-1]]+s[order[j]])/2
                sigma=np.sqrt(np.maximum(1-s*s,1e-16)/(4*n[ix]))
                uncertainty=entropy(ndtr(-abs(s-t)/sigma)).sum()
                gain=-m*(d-1)/2*np.log(max(1-reduction[best]/s0,np.finfo(float).eps))-m*entropy(j/m)-d/2*np.log(m)-uncertainty
                node.update(gain=float(gain),boundary_entropy=float(uncertainty))
                if gain>0:
                    node.update(axis=v.tolist(),threshold=float(t))
                    stack.extend([(path+'1',ix[order[j:]]),(path+'0',ix[order[:j]])])
                    continue
        node['label']=k
        labels[ix]=k
        k+=1
    return labels,nodes
