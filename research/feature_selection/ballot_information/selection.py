"""Task-conditioned ballot category coarsening, evaluated with a frozen clusterer."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.spatial.distance import cdist
P=Path(__file__).resolve().parent
A=P.parent
sys.path.insert(0,str(A/'profile_cover'))
from evaluate import load,old,measure,chance,data_draw,IDS

def table(p,y):
    a=np.zeros((y.max()+1,p.shape[1]))
    np.add.at(a,y,p)
    return a

def signatures(p,y,fold):
    a=table(p,y); mass=a.sum(0)
    v=a/np.maximum(mass,1e-300)
    cost=cdist(v.T,v.T,'cityblock')/2
    for j in range(8):
        # Align all cluster rows when the omitted block contains no member of a class.
        b=a.copy();np.add.at(b,y[fold==j],-p[fold==j]);b=np.maximum(b,0)
        m=b.sum(0);w=b/np.maximum(m,1e-300)
        d=cdist(w.T,w.T,'cityblock')/2
        d[m<=1e-12,:]=np.inf;d[:,m<=1e-12]=np.inf
        cost=np.maximum(cost,d)
    np.fill_diagonal(cost,np.inf)
    return cost,v,mass/len(y)

def code(B):return ' '.join(str(j+1) for j in sorted(B))

def form(a,b):
    return (all(b[k]<=a[k]+min(.01,.1*max(a[k],.05))+1e-12 for k in ['q','worst','bigq'] if np.isfinite(a[k])) and
        b['sil']>=a['sil']-.02 and b['c10']>=a['c10']-.02 and b['unjustified']<=a['unjustified']+.02)

def fit(x,y,cfg,F,names,extra=()):
    n,d=x.shape;p=x/x.sum(1,keepdims=True)
    fold=np.random.default_rng(97831).permutation(n)%8
    costs,v,m=signatures(p,y,fold)
    prior=np.bincount(y)/n
    features=[]
    for j,name in enumerate(names):
        var=p[:,j]*(1-p[:,j])/x.sum(1)
        V=np.bincount(y,weights=var,minlength=len(prior))
        se=np.sqrt((V*(1-v[:,j])**2+(V.sum()-V)*v[:,j]**2).clip(0))/(n*m[j]) if m[j]>0 else np.full(len(prior),np.nan)
        features.append(dict(position=j+1,feature=name,mass=m[j],evidence_tv=abs(v[:,j]-prior).sum()/2,
            info_nats=m[j]*rel_entr(v[:,j],prior).sum(),noise_tv_scale=.5*se.sum(),
            closest_position=costs[j].argmin()+1,closest_diameter=costs[j].min()))
    j,h=np.unravel_index(costs.argmin(),costs.shape);B=tuple(sorted((int(j),int(h))));path=[B]
    def diam(c,b):return max(c[j,h] for j in b for h in b if j<h)
    while len(B)<d-1 and diam(costs,B)<=.05:
        cand=min((tuple(sorted((*B,j))) for j in range(d) if j not in B),key=lambda b:(diam(costs,b),b))
        if diam(costs,cand)>.05:break
        path.append(cand);B=cand
    base=measure(F,y);trials=[];choice=();zbest=y
    for b in dict.fromkeys(list(reversed(path))+([extra] if extra else [])):
        masks=tuple(sorted([1<<j for j in range(d) if j not in b]+[sum(1<<j for j in b)]))
        W=old.exact_matrix(x,masks);z=old.fit(W,cfg)[0]
        g=measure(F,z);cz,_,_=signatures(p,z,fold)
        loss=0.
        vb=(v[:,b]*m[list(b)]).sum(1)/m[list(b)].sum()
        for j in b:loss+=m[j]*rel_entr(v[:,j],vb).sum()
        accepted=max(diam(costs,b),diam(cz,b))<=.05 and form(base,g)
        trials.append(dict(block=code(b),reference_diameter=diam(costs,b),candidate_diameter=diam(cz,b),info_loss_nats=loss,passes=accepted,**g))
        if accepted and not choice and b in path:choice=b;zbest=z
        if choice and (not extra or extra==b or any(t['block']==code(extra) for t in trials)):break
    return base,choice,zbest,features,trials

def main():
    native=[];allfeat=[];checks=[];replays=[]
    for i in IDS:
        keys,x,names,*_=load(i)
        with np.load(A/f'stable_links/results/{i}/ensemble/native.npz') as arc:
            np.testing.assert_array_equal(keys.source_line,arc['source_line'])
            cfg=str(arc['alg']),int(arc['k']);y=arc['y']
        F=old.exact_matrix(x,old.atom(x.shape[1]))
        base,b,z,fs,rows=fit(x,y,cfg,F,names)
        allfeat.extend(dict(id=i,**v) for v in fs);checks.extend(dict(id=i,**v) for v in rows)
        ok=bool(b)
        if b:
            for h,model in enumerate(['hyper','multi']):
                part=[]
                for j in range(4):
                    seed=1801490000+i*100+h*10+j
                    u=data_draw(x,names,seed,model);D=old.exact_matrix(u,old.atom(u.shape[1]))
                    y2=old.fit(D,cfg)[0];_,b2,z2,_,rr=fit(u,y2,cfg,D,names,b)
                    ar0,j0,_=chance(y,y2,seed);ar,jj,_=chance(z,z2,seed)
                    fixed=next(r for r in rr if r['block']==code(b))
                    part.append(dict(id=i,model=model,rep=j,seed=seed,block=code(b2),same=b2==b,fixed_pass=fixed['passes'],
                        ARI=ar,J=jj.mean(),delta_ARI=ar-ar0,delta_J=jj.mean()-j0.mean()))
                ok &= sum(r['same'] for r in part)>=3 and all(r['fixed_pass'] for r in part) and all(np.mean([r[c] for r in part])>=-.02 for c in ['delta_ARI','delta_J'])
                replays.extend(part)
        native.append(dict(id=i,n=len(x),k=cfg[1],alg=cfg[0],proposed=code(b),accepted=code(b) if ok else '',dim=x.shape[1]-1-(len(b)-1 if ok else 0),**base))
        print(i,code(b),ok,flush=True)
    for name,obj in [('reference',native),('information',allfeat),('comparisons',checks),('replays',replays)]:
        if obj:pd.DataFrame(obj).to_csv(P/(name+'.csv'),index=False)
if __name__=='__main__':main()
