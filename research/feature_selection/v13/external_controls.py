from prefix13 import sample
from controls import old,setting,BASE,ROOT,np,pd,save,ari,load,shares,lossrows,weights,bound
from structure12 import evaluate
import study,features12
study.OUT=ROOT/'results/legacy12_samples';features12.OUT=study.OUT
def synthetic_check():
    for sc in range(5):
        for j in range(12):
            c,p,z=sample(sc,j);names=['x'+str(k) for k in range(c.shape[1])]
            canon,order=old.canonical(c,names);rows,labs=evaluate(canon);ref,_=setting(rows);cfg=ref['alg'],ref['k']
            a=old.Pipeline(c,names);s=a.run(assignments_only=True)['A'][0];a_ext=a.external(s)
            row=dict(sc=sc,j=j,A=old.name(a_ext),A_dim=old.coords(s,c.shape[1]),full_k=cfg[1],full_alg=cfg[0],full_q=ref['q'],full_c10=ref['c10'],true_ARI_full=ari(z,labs[cfg]) if z is not None else np.nan)
            if j==0:
                tag=900+sc
                f=pd.DataFrame(dict(source_line=np.arange(len(c))+2,uik=np.arange(len(c))))
                old.data=lambda key:(f,c,names)
                study.save("labels",str(tag),f.assign(full=labs[cfg]+1))
                features12.run(tag)
                b=pd.read_csv(study.OUT/'B_choices'/f'{tag}.csv').iloc[-1]
                y=pd.read_csv(study.OUT/'B_labels'/f'{tag}_adaptive.csv').label
                row.update(B=b.s,B_dim=b.dim,B_k=b.k,B_C10=b.c10,B_q=b.q,true_ARI_B=ari(z,y) if z is not None else np.nan)
            save('synthetic_legacy',f'S{sc}_{j:02}',[row])
def attributes():
    for i in range(1,21):
        _,c,names=load(i);p=shares(c);N=c.sum(1);tr,va=np.array_split(np.random.default_rng(130031).permutation(len(c)),2)
        tr=tr[N[tr]>1];va=va[N[va]>1];mu=p[tr].mean(0);out=[]
        for j,name in enumerate(names):
            opts=[]
            for h in range(len(names)):
                if h==j:continue
                g=(j,h);w=weights(mu,g)
                opts.append((lossrows(p[tr],N[tr],g,w).mean(),h))
            _,h=min(opts);g=(j,h);w=weights(mu,g);x=p[va,j];s=p[va][:,g].sum(1)
            noise=(p[:,j]*(1-p[:,j])/np.maximum(1,N-1)).mean()
            valid_risk=lossrows(p[va],N[va],g,w)
            out.append(dict(position=j+1,name=name,variance=p[:,j].var(ddof=1),noise=noise,signal=p[:,j].var(ddof=1)-noise,
                   partner=h+1,residual_RMS=np.sqrt(np.mean((x-s*w[0])**2)),risk=valid_risk.mean(),risk_upper=bound(valid_risk),
                   TV_component=.5*np.abs(x-np.median(x)).mean()))
        save('utility',f'{i:02}',out)
if __name__=='__main__':attributes();synthetic_check()
