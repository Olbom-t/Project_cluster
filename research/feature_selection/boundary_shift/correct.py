"""One sweep over statistically supported shifts of adjacent Hellinger profiles."""
import numpy as np
from scipy.stats import norm,t

def pairs(F,ix):
    a,b=np.triu_indices(len(ix),1)
    return F[ix[a],ix[b]]

def tail(dist):
    n=len(dist)
    k=int(np.ceil(.05*n))
    return np.quantile(dist,.95),np.partition(dist,n-k)[-k:].mean()

def adjust(x,F,y):
    N=x.sum(1)
    z=np.sqrt((x+.5)/(N[:,None]+x.shape[1]/2))
    members=[np.flatnonzero(y==g) for g in range(y.max()+1)]
    centers=np.stack([z[ix].mean(0) for ix in members])
    folds=np.random.default_rng(97831).permutation(len(x))%8
    jack=[]
    for ix in members:
        subs=[ix[folds[ix]!=b] for b in range(8)]
        jack.append(np.stack([z[s].mean(0) for s in subs]) if all(len(s) for s in subs) else None)
    vectors=[pairs(F,ix) for ix in members]
    old_tail=[tail(v) if len(v) else (np.nan,np.nan) for v in vectors]
    current_q=np.quantile(np.concatenate(vectors),.95)
    def moves(g,h):
        ix=members[g]
        a=z[ix]
        v=centers[h]-centers[g]
        gain=2*(a@v)+centers[g]@centers[g]-centers[h]@centers[h]
        proj=a@v
        se=np.sqrt(np.maximum(0,(v@v-proj**2)/N[ix]))
        delta=2*a@(jack[h]-jack[g]).T+np.sum(jack[g]**2-jack[h]**2,axis=1)
        ix=ix[gain>t.ppf(.95,7)*np.sqrt(7)*delta.std(1)+norm.ppf(.95)*se]
        good=[]
        for i in ix:
            own=members[g][members[g]!=i]
            if np.quantile(F[i,members[h]],.95)<np.quantile(F[i,own],.95):
                good.append(i)
        return np.asarray(good,int),len(ix)
    log=[];proposals=[]
    for g,c in enumerate(centers):
        for h in range(g+1,len(centers)):
            inside=np.sum((centers-c)*(centers-centers[h]),axis=1)
            if np.any(inside<0):continue
            rec=dict(g=g+1,h=h+1)
            log.append(rec)
            if min(len(members[g]),len(members[h]))<2 or jack[g] is None or jack[h] is None:
                rec['decision']='insufficient';continue
            gh,ag=moves(g,h);hg,ah=moves(h,g)
            rec.update(confident=ag+ah,offered=len(gh)+len(hg),gh=len(gh),hg=len(hg))
            if not rec['offered']:
                rec['decision']='no_moves';continue
            left=np.r_[np.setdiff1d(members[g],gh),hg]
            right=np.r_[np.setdiff1d(members[h],hg),gh]
            if min(len(left),len(right))<2:
                rec['decision']='size';continue
            vg,vh=pairs(F,left),pairs(F,right)
            after=np.array([tail(vg),tail(vh)])
            before=np.array([old_tail[g],old_tail[h]])
            diff=after-before
            rec.update(delta_q_g=diff[0,0],delta_q_h=diff[1,0],delta_es_g=diff[0,1],delta_es_h=diff[1,1])
            if np.any(diff>1e-12):
                rec['decision']='local_tail';continue
            benefit=max(before[:,0])-max(after[:,0])
            proposals.append((-benefit,g,h,gh,hg,vg,vh,rec))
    used=set();result=y.copy()
    for neg,g,h,gh,hg,vg,vh,rec in sorted(proposals,key=lambda item:item[:3]):
        if {g,h}&used:
            rec['decision']='overlap';continue
        proposed=list(vectors)
        proposed[g],proposed[h]=vg,vh
        q=np.quantile(np.concatenate(proposed),.95)
        if q>current_q+1e-12 or (neg>=-1e-12 and q>=current_q-1e-12):
            rec['decision']='global_tail';continue
        result[gh],result[hg]=h,g
        used.update([g,h])
        rec.update(decision='accepted',global_gain=current_q-q)
        vectors,current_q=proposed,q
    return result,log
