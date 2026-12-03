"""Symmetric native comparison, in unweighted full TV, for any two alternatives."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t
HERE=Path(__file__).resolve().parent
AREA=HERE.parent
sys.path.insert(0,str(AREA/"cm1_mixed"))
from assignment_audit import groupinfo
from near_search import old,ext
TOL=1e-12
TAU=.02

def islands(F):
    count,labels=connected_components(csr_matrix(F<=.10+TOL),directed=False)
    if count==1:return []
    out=[]
    for h in range(count):
        ix=np.flatnonzero(labels==h)
        if all(F[j,ix].max()<=.10+TOL for j in ix):
            out.append(ix)
    return out

class Space:
    def __init__(self,F,mult):
        self.F=F
        self.mult=mult
        self.order=old.order_matrix(F)
        self.islands=islands(F)
        self.nearest=np.array([min(F[j,:j].min(initial=np.inf),F[j,j+1:].min(initial=np.inf)) for j in range(len(F))])

    def describe(self,W,z):
        F=self.F
        _,size,q=groupinfo(F,z)
        single=size==1
        a=ext.margins(F,z)
        b=a if F is W else ext.margins(W,z)
        sign=(~single)&(((a>TAU+TOL)&(b<=TOL))|((b>TAU+TOL)&(a<=TOL)))
        Q=np.nan_to_num(q,nan=0.)
        A=np.maximum(0,-np.where(single,0,a))
        U=single*np.maximum(0,.10-self.nearest)
        collapse=0
        if F is not W:
            for j in range(len(F)):
                collapse+=int(np.sum((F[j,:j]>.10+TOL)&(W[j,:j]<=TAU+TOL)))
        sizes=np.bincount(z)
        damaged=[int(ix[0]) for ix in self.islands if np.any(z[ix]!=z[ix[0]]) or sizes[z[ix[0]]]!=len(ix)]
        g=old.geometry(self.order,z,len(sizes),True)
        g["sil"]=old.silhouette(F,z,len(sizes))
        return dict(local=np.column_stack([Q,A,U]),z=z,pairs=collapse,sign=int(sign.sum()),island_loss=len(damaged),
                    islands=len(self.islands),island_single=sum(len(v)==1 for v in self.islands),g=g)

    def compare(self,challenger,competitor):
        """One ordered evaluation; reversing the arguments evaluates the opposite claim."""
        c,r=challenger,competitor
        g,b=c["g"],r["g"]
        d=c["local"]-r["local"]
        tol=np.array([.01,TAU,TAU])
        delta=g['q']-b['q']
        upper=delta+t.ppf(1-.05/self.mult,7)*np.sqrt(7)*np.std(g['jq']-b['jq'])
        def eps(key):return min(old.v.eps(g[key]),old.v.eps(b[key]))
        qpath=delta<=-.01+TOL and upper<0
        cpath=g['c10']-b['c10']>=.05-TOL and delta<=.01+TOL
        checks=dict(local=not np.any(d>tol+TOL),local_gain=np.any(d< -tol-TOL),
            pairs=c['pairs']==0,sign=c['sign']==0,islands=c['island_loss']==0,
            cover_NI=g['c10']>=b['c10']-.02-TOL,silhouette=g['sil']>=b['sil']-.02-TOL,
            Q_bound=upper<=eps('q')+TOL,largest=g['bigq']<=b['bigq']+eps('bigq')+TOL,
            worst=g['worst']<=b['worst']+eps('worst')+TOL,gain=qpath or cpath)
        loss=np.any(d>tol+TOL,axis=1)
        return dict(native=all(checks.values()),failed=','.join(k for k,v in checks.items() if not v),
            q=g['q'],ref_q=b['q'],c10=g['c10'],ref_c10=b['c10'],sil=g['sil'],bigq=g['bigq'],worst_q=g['worst'],
            absolute=g['c10']>=.90-TOL,upper=upper,qpath=qpath,cpath=cpath,pairs=c['pairs'],sign=c['sign'],
            islands=c['islands'],island_single=c['island_single'],damaged=c['island_loss'],ref_damaged=r['island_loss'],
            local_bad=int(loss.sum()),q_bad=int((d[:,0]>.01+TOL).sum()),a_bad=int((d[:,1]>TAU+TOL).sum()),
            u_bad=int((d[:,2]>TAU+TOL).sum()),local_improved=int(np.any(d< -tol-TOL,axis=1).sum()),
            max_dQ=d[:,0].max(),max_dA=d[:,1].max(),max_dU=d[:,2].max(),
            line_index=int(np.argmax(d[:,0])),gain_Q=-delta,gain_C=g['c10']-b['c10'])
