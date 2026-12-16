"""Read cached outputs. Recalculate no assignments or draws."""
from run_all import *
from routines import local,margins
import gzip,os
R=P/'results'; R.mkdir(exist_ok=True)
modes=['12.0-D','12 + a18','Дерево','Фиксация','Переотбор']
def campaign(i):
    path,x,names,arc,mask=data(i);n,d=x.shape
    df=pd.read_csv(path/'input.csv')
    region=pd.read_csv(P/'registry.csv').set_index('id').loc[i,'region']
    typ='Дума' if d==14 else 'Президент'
    cohort=('основные' if i in (2,3,5,6,7,10,14,16,17,19) else 'отложенные' if i>20 else 'дополнительные')
    meta=dict(id=i,region=region,type=typ,subset=cohort)
    sets=[];trials=[];groups=[];peers=[];individual=[]
    for j in range(9):
        with np.load(path/f'run{j}.npz') as u:
            sets.append((u['ys'],['FULL',str(u['mask']),'FULL',str(u['fixed']),str(u['chosen'])],int(u['seed'])))
    scores=[pd.read_csv(path/f'scores{j}.csv') for j in range(9)]
    D=f.exact_matrix(x,f.atom(d));prob=x/x.sum(1,keepdims=True)
    fold=np.random.default_rng(97831).permutation(n)%8
    rows=[];costs={};descs={}
    for a,mode in enumerate(modes):
        mi=dict(**meta,v=a+1,mode=mode)
        y=sets[0][0][a];s=sets[0][1][a];sp=spec(s,d)
        k=y.max()+1;sz=np.bincount(y)
        r=len(sp)-int(sum(sp)==2**d-1)
        orig=scores[0].iloc[a].to_dict()
        assert orig['k']==k and sum(map(int,orig['sizes'].split()))==n
        record=dict(**mi,n=n,r0=d-1,r=r,shrink=1-r/(d-1),alg=arc.alg.iloc[0] if a<2 else 'Hellinger',blocks=E.show(sp,d),omit=' '.join(str(t+1) for t in range(d) if not (sum(sp)>>t&1)),mask=s,**orig,minimum=min(sz),maximum=max(sz),single=sum(sz==1))
        averages=[];avj=[]
        for h,m in enumerate(['H','M']):
            batch=[];js=[]
            for l in range(4):
                j=1+l+4*h;labs,ss,seed=sets[j];z=labs[a];sk=ss[a];b=spec(sk,d)
                ari,J,_=f.chance(y,z,114500+l)
                entry=dict(**mi,model=m,rep=l,seed=seed,mask=sk,dim=len(b)-int(sum(b)==2**d-1),same=int(sk==s),same_k=int(z.max()+1==k),
                    ari=ari,J=J.mean(),**scores[j].iloc[a].to_dict())
                trials.append(entry);batch.append(entry);js.append(J)
            bdf=pd.DataFrame(batch)
            averages.append(bdf.mean(numeric_only=True))
            avj.append(np.mean(js,axis=0))
            for col in ['ari','J','same','same_k','dim','k']:
                record[col+m]=averages[-1][col]
            record['one'+m]=sum(bdf.k==1)
            if k==1:record['ari'+m]=record['J'+m]=np.nan
        key=y.tobytes()
        if key not in descs:
            mar=margins(D,y)
            shape=[]
            for g,size in enumerate(sz):
                ix=np.flatnonzero(y==g)
                q=u=np.nan
                if size>=2:
                    v,bits=f.distances(D,ix,fold)
                    q=np.quantile(v,.95)
                    if q<=.20+1e-12:
                        cuts=[v[(bits&(1<<t))==0] for t in range(8)]
                        if all(map(len,cuts)):
                            u=q+f.critical(k)*np.std([np.quantile(c,.95) for c in cuts])
                        del cuts
                shape.append((q,u))
            descs[key]=(mar,np.array(shape),local(D,y,np.arange(n),fold,-1) if k>1 else None)
        mar,shape,cur=descs[key]
        for t in [10,15,20]:
            assert np.isclose((shape[y,1]<=t/100+1e-12).mean(),orig[f'c{t}'])
        assert np.isclose(np.nanmax(shape[:,0]),orig['worst'])
        cover=shape[y,1]<=.10+1e-12
        reliable=cover&(mar>0)&(avj[0]>=.5)&(avj[1]>=.5)
        record['reliable']=reliable.mean()
        baseline=sets[0][0][0 if a<2 else 2]
        ref=descs[baseline.tobytes()][2]
        delta=cur-ref if cur is not None and ref is not None else np.full((n,3),np.nan)
        harm=(delta>np.array([.01,.02,.02])+1e-12).any(1)
        hard=(delta>.05+1e-12).any(1)
        if ref is not None and cur is not None:
            concentration=max(max(np.bincount(t[harm],minlength=t.max()+1)/np.bincount(t)) for t in (y,baseline))
            iso=((D<=.10+1e-12).sum(1)==1)&harm
            record.update(harm=harm.sum(),harm_share=harm.mean(),hard=hard.sum(),peak=delta.max(),concentration=concentration,isolates=iso.sum(),P1=int(not hard.any() and harm.mean()<=.05 and concentration<=.1 and not iso.any()))
        else:record.update({c:np.nan for c in ('harm','harm_share','hard','peak','concentration','isolates','P1')})
        for g,size in enumerate(sz):
            ix=y==g
            groups.append(dict(id=i,v=a+1,group=g+1,n=size,q=shape[g,0],c10=int(shape[g,1]<=.1+1e-12),c15=int(shape[g,1]<=.15+1e-12),c20=int(shape[g,1]<=.2+1e-12),
                margin=np.median(mar[ix]) if size>1 and k>1 else np.nan,reliable=reliable[ix].mean(),**{f'p{t+1}':v for t,v in enumerate(prob[ix].mean(0))}))
        indiv=pd.DataFrame(dict(id=i,v=a+1,source_line=df.source_line,uik=df.uik,group=y+1,margin=np.where(np.isfinite(mar),mar,np.nan),JH=avj[0],JM=avj[1],reliable=reliable,E=delta[:,0],A=delta[:,1],L=delta[:,2]))
        individual.append(indiv)
        rows.append(record)
    for name,obj in [('summary',rows),('groups',groups),('trials',trials)]:
        pd.DataFrame(obj).to_csv(path/f'{name}.csv',index=False)
    pd.DataFrame({'id':i,'position':np.arange(d)+1,'name':names,'mean':prob.mean(0)}).to_csv(path/'names.csv',index=False)
    pd.concat(individual).to_csv(path/'uik.csv.gz',index=False,float_format='%.9g',compression='gzip')
    print('Analyzed',i,n,rows[2]['k'],rows[3]['k'],flush=True)
def collect():
    for name in ['summary','trials','groups','names','tree_bank']:
        pd.concat([pd.read_csv(P/str(i)/(name+'.csv'),dtype={'mask':str}).assign(id=i) for i in range(1,25)],ignore_index=True).to_csv(R/(name+'.csv'),index=False)
    # A single original leaf has no interpretable partition stability.
    d=pd.read_csv(R/'summary.csv')
    empty=set(map(tuple,d.loc[d.k==1,['id','v']].values))
    trial=pd.read_csv(R/'trials.csv',dtype={'mask':str})
    trial.loc[[key in empty for key in zip(trial.id,trial.v)],['ari','J']]=np.nan
    trial.to_csv(R/'trials.csv',index=False)
    with gzip.open(R/'uik.csv.gz','wt') as out:
        for i in range(1,25):
            u=pd.read_csv(P/str(i)/'uik.csv.gz',dtype={'uik':str})
            u.loc[u.v.isin([v for j,v in empty if j==i]),['JH','JM']]=np.nan
            u.to_csv(out,index=False,header=(i==1),float_format='%.9g')
if __name__=='__main__':
    wait='--watch' in sys.argv
    while True:
        pending=[]
        for i in range(1,25):
            if (P/str(i)/'uik.csv.gz').exists():continue
            if (P/str(i)/'run8.npz').exists():campaign(i)
            else:pending.append(i)
        if not pending:collect();break
        if not wait:break
        time.sleep(8)
