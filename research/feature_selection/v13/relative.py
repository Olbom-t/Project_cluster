"""Separate conditional evidence on representation, relative partitions, absolute quality and stability."""
from study13 import *
from itertools import combinations
def work(i):
    f,c,names=load(i);p=shares(c);s,_,hist,_=search(c);base=full(c.shape[1]);by=tree(p);bk=choose(p,by)
    b=by[bk];orig,_=geometric(p,b)
    draws=[]
    for h,m in enumerate(['H','M']):
        for j in range(16):
            x=shares(draw(c,1720000+1000*i+100*h+j,m));z=tree(x);draws.append((m,x,ari(b,z[choose(x,z)])))
    rows=[]
    for name,_ in hist:
        s=decode(name);z=tree(project(p,s));k=choose(p,z);y=z[k];g,_=geometric(p,y)
        dd={'H':[],'M':[]}
        for m,x,ref in draws:
            zz=tree(project(x,s));dd[m].append(ari(y,zz[choose(x,zz)])-ref)
        qa=g['q95']-orig['q95'];ca=g['C10']-orig['C10'];sa=g['sil']-orig['sil']
        tr=dict(s=name,k=k,dim=len(s)-1,dQ95=qa,dC10=ca,dSil=sa,C10=g['C10'],absolute=g['C10']>=.9)
        for m in dd:tr.update({f'dARI_{m}':np.mean(dd[m]),f'lower_{m}':bound(dd[m],False,.025/max(len(hist),1))})
        tr['relative_NI']=(qa<=.01 and ca>=-.02 and sa>=-.02 and min(tr['lower_H'],tr['lower_M'])>-.02)
        tr['quality_gain']=qa<-.01 or ca>.02 or sa>.02
        tr['stability_gain']=max(tr['lower_H'],tr['lower_M'])>0 and max(np.mean(dd['H']),np.mean(dd['M']))>.02 and any(tr['lower_'+m]>0 and tr['dARI_'+m]>.02 for m in dd)
        tr['joint_gain']=tr['relative_NI'] and tr['quality_gain'] and tr['stability_gain']
        rows.append(tr)
    save('relative',f'{i:02}',rows)
    # Explicit paired interventions with/without a background merge on one common panel.
    r=np.random.default_rng(134811);ix=np.sort(r.choice(len(p),min(256,len(p)),replace=False));a=p[ix]
    if hist:first=next(b for b in decode(hist[0][0]) if len(b)==2)
    else:first=tuple(sorted(np.argsort(a.mean(0))[:2]))
    effects=[]
    contexts=[full(len(names)),tuple(sorted([first]+[g for g in full(len(names)) if g[0] not in first]))]
    for idx,context in enumerate(contexts):
        z=tree(project(a,context),[3,20]);orig_metrics={k:profile(a,z[k]) for k in z}
        for g,h in combinations(context,2):
            s=tuple(sorted([tuple(sorted(g+h))]+[v for v in context if v not in (g,h)]))
            lab=tree(project(a,s),[3,20])
            for k in z:
                v,w=profile(a,lab[k]);x,y=orig_metrics[k]
                effects.append(dict(context=code(context),background=idx,left=code((g,)),right=code((h,)),k=k,ARI=ari(z[k],lab[k]),dRadius=(v-x).mean(),dGap=(w-y).mean()))
    save('conditional',f'{i:02}',effects)
if __name__=='__main__':
    for i in range(1,21):work(i);print(i,flush=True)
