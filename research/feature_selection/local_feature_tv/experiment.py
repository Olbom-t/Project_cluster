from local import HERE,old,np,measures,improve,shape,ancestry
from td1_runs import DEV,src,real_dir,pd,write,read
from structure12 import evaluate_outer,setting,key,chance
from itertools import combinations
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import t
import sys,time

def mask_bank(raw):
    d=raw.shape[1];atoms=old.atom(d)
    small=np.argsort((raw/raw.sum(1,keepdims=True)).mean(0),kind='stable')[:4]
    for j in range(d):
        yield tuple(b for b in atoms if b!=1<<j),'omit',str(j+1)
    for a,b in combinations(sorted(map(int,small)),2):
        others=tuple(v for v in atoms if v not in (1<<a,1<<b))
        yield others,'pair',f'{a+1},{b+1}'
        yield tuple(sorted((*others,(1<<a)+(1<<b)))),'merge',f'{a+1},{b+1}'

def screen(raw,alg,k):
    n=len(raw);ix=np.random.default_rng(84631).permutation(n)[:192]
    raw=raw[ix];c,order=old.canonical(raw,list(map(str,range(raw.shape[1]))))
    atom=old.atom(len(order));F=old.exact_matrix(c,atom);o=old.order_matrix(F)
    ident=(alg,min(k,12))
    y=old.fit(F,ident)[0];base=measures(F,o,y)
    _,b,_,_=improve(F,F,o,y,base)
    rows=[];rank=[]
    def rank_of(g,loss,s):
        checks=[g['q']>base['q']+old.v.eps(base['q']),g['sil']<base['sil']-.02,
                g['c10']<base['c10']-.02,g['bigq']>base['bigq']+old.v.eps(base['bigq']),
                g['worst']>base['worst']+old.v.eps(base['worst'])]
        return (sum(checks),g['c10']<.90,-int((g['c10']+1e-12)/.02),g['q'],loss,s)
    for s,op,cols in mask_bank(raw):
        D=old.exact_matrix(c,old.backmap(s,order));y=old.fit(D,ident)[0]
        g=measures(F,o,y);_,h,_,_=improve(F,D,o,y,g);loss=np.max(F-D)
        r=dict(mask=old.name(s),op=op,cols=cols,dim=old.coords(s,len(order)),loss=loss)
        for field in ('q','c10','sil','worst'):
            r['pre_'+field]=g[field]-base[field];r['post_'+field]=h[field]-b[field]
            r['I_'+field]=r['post_'+field]-r['pre_'+field]
        rows.append(r)
        if r['dim']<len(order)-1:rank.append(min(rank_of(g,loss,s),rank_of(h,loss,s)))
    nom=min(rank)[-1]
    return nom,rows

def native_ok(g,b):
    return ((g['c10']-b['c10']>=.05-1e-12 and g['q']-b['q']<=.01+1e-12)
         or (b['q']-g['q']>=.01-1e-12 and g['c10']-b['c10']>=-.02-1e-12))

def run(job):
    i,m,j=job
    folder=HERE/'results'/f'{i:02}';folder.mkdir(exist_ok=True,parents=True)
    tag=f'{m}_{j:02}' if m else 'native'
    dest=folder/(tag+'.csv')
    if dest.exists():return
    if m:
        native=read(folder/'native.csv').query("mode=='adaptive'")
        viable=native.qualifies.any()
        if j>=4 and not viable:return
    start=time.perf_counter()
    f,raw,ids,_,_=src(i);n,d=raw.shape
    c,order=old.canonical(raw,ids)
    bas=real_dir(i);nativebase=read(bas/f'decisions/{i:02}.csv').query("mode=='default'").iloc[0]
    native_id=(nativebase.alg,int(nativebase.k))
    ident=native_id
    if m:
        c=old.draw(c,8121000+i*1000+j+100000*(m=='multi'),m)
        raw=c[:,np.argsort(order)]
        c,order=old.canonical(raw,ids)
        arc=read(bas/f'outer/{i:02}_{m}_{j:02}.csv').query("mode=='joint'").iloc[0]
        ident=(arc.alg,int(arc.k))
    atom=old.atom(d)
    F=old.exact_matrix(c,atom);o=old.order_matrix(F)
    nom,diag=screen(raw,*ident)
    if not m:write(folder/'screen.csv',pd.DataFrame(diag).assign(file=i,selected=lambda x:x['mask']==old.name(nom)))
    nomfix=old.spec(native.query("arm=='D'").iloc[0]['mask']) if m else nom
    labels={};rows=[];cache={}
    for mode in ('fixed','adaptive'):
        full_id=native_id if mode=='fixed' else ident
        s=nomfix if mode=='fixed' else nom
        canon=old.backmap(s,order)
        W=old.exact_matrix(c,canon)
        for side,view,mask in [('A',F,atom),('C',W,s)]:
            if side=='C' and mode=='adaptive':
                grid,labs=evaluate_outer(c,ident,canon)
                r=setting(grid)[0];cfg=key(r);y=labs[cfg]
            else:
                cfg=full_id;y=old.fit(view,cfg)[0]
            key_cache=mask,cfg
            if key_cache not in cache:
                base=measures(F,o,y)
                z,g,path,tried=improve(F,view,o,y,base)
                cache[key_cache]=[(y,base,'',{}),(z,g,path,tried)]
            for a,(yy,g,path,tried) in zip(('A','B') if side=='A' else ('C','D'),cache[key_cache]):
                labels[mode,a]=yy
                if a=='A':baseg=g
                r=dict(file=i,n=n,mode=mode,arm=a,model=m or 'native',rep=j,mask=old.name(mask),dim=old.coords(mask,d),start_alg=cfg[0],start_k=cfg[1],
                    **{k:g[k] for k in ('k','median','q90','q','c5','c10','c15','c20','sil','worst','big','bigq')},path=path,proposals=str(tried))
                r['loss']=float((F-view).max()) if side=='C' else 0
                r['rec']=old.reconstruct(raw,s) if side=='C' else 0
                r['shape']=shape(g,baseg)
                r['residue']=ancestry(labels[mode,'A'],yy,baseg,g)
                r['upper_dQ']=g['q']-baseg['q']+t.ppf(1-.05/3,7)*np.sqrt(7)*np.std(g['jq']-baseg['jq'])
                r['geometric']=r['loss']<=.02+1e-12 and r['rec']<=.02+1e-12
                r['qualifies']=a!='A' and native_ok(g,baseg) and r['shape'] and r['residue'] and (side=='A' or (r['c10']>=.9-1e-12 and r['upper_dQ']<=old.v.eps(baseg['q'])))
                if m:
                    orig=pd.read_csv(folder/'labels.csv')[mode+'_'+a].to_numpy()-1
                    ar,peer,grp=chance(orig,yy,91000+j)
                    r.update(ARI=ar,J=peer.mean(),weak=(peer<.5).mean(),groupJ=grp.mean(),same_mask=mask==(atom if side=='A' else nomfix))
                rows.append(r)
    for r in rows:
        a=r['arm']
        if r['mode']=='adaptive' and r['k']>ident[1]:
            r['qualifies'] &= next(z['qualifies'] for z in rows if z['mode']=='fixed' and z['arm']==a)
        r['seconds_file']=time.perf_counter()-start
    if not m:
        lab=f[['source_line','uik']].copy()
        for (mode,a),y in labels.items():lab[mode+'_'+a]=y+1
        assert np.array_equal(lab.adaptive_A,read(bas/f'labels/{i:02}.csv').full)
        write(folder/'labels.csv',lab)
    write(dest,rows)
if __name__=='__main__':
    jobs=[(i,None,0) for i in DEV] if sys.argv[1]=='native' else [(i,m,j) for j in range(16) for m in ['hyper','multi'] for i in DEV]
    with ProcessPoolExecutor(2) as pool:list(pool.map(run,jobs,chunksize=1))
