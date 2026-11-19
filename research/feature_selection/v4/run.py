"""Run a whole-file analysis and export confirmed groups and all unassigned precincts."""
import argparse,hashlib,json,resource,time
import pandas as pd
from method import *

CFG=json.loads((ROOT/'protocol.json').read_text())


def dump(path,obj):
    def native(x):
        if isinstance(x,np.generic):return native(x.item())
        if isinstance(x,float) and not np.isfinite(x):return None
        if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [native(v) for v in x]
        return x
    path.write_text(json.dumps(native(obj),ensure_ascii=False,indent=2,allow_nan=False))


def analyze(frame,counts,p,names,out,m,tau):
    out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    alg=CFG['algorithm'];g=Array(p,tau)
    final,first,models,gate=decide(counts,g,alg,m,CFG['original_decision_seed'],CFG['inner'])
    base=models[g.full];y=models[final];v,rows=g.stats(y,True)
    refs={'full':base,'final':y,'first':models[first]}
    keys={'full':g.full,'final':final,'first':first}
    repeats=[];nested=[];detail=[];scores={name:[] for name in refs}; nested_scores=[]
    for j in range(CFG['fixed_repeats']):
        c,q=sample(counts,CFG['outer_seed']+j);tr=Array(q,tau)
        if j<CFG['complete_outer_repeats']:
            chosen,nom,zm,_=decide(c,tr,alg,m,CFG['nested_seed']+100*j,CFG['inner'])
        else:
            rank,zm=nominate(tr,alg,m);nom=rank[0] if rank else g.full
        for k in set(keys.values())-{*zm}:
            zm[k]=tr.partition(k,alg,m)
        def record(orig,lab):
            pert,_=tr.stats(lab);unch,_=g.stats(lab)
            return dict(ari=ari(orig,lab),coverage=pert['coverage'],F_perturbed=pert['F'],
                worst_perturbed=pert['worst'],F_original=unch['F'],worst_original=unch['worst'],
                good_coverage_original=unch['good_coverage'],k=pert['k'])
        for name,orig in refs.items():
            z=zm[keys[name]]
            repeats.append(dict(rep=j,profile=name,nom=nom,**record(orig,z)))
            scores[name].append(overlap(orig,z))
        if j<CFG['complete_outer_repeats']:
            nested.append(dict(rep=j,mask=chosen,nom=nom,**record(y,zm[chosen])))
            nested_scores.append(overlap(y,zm[chosen]))
    baseline,_=g.stats(base)
    for name,orig in refs.items():
        _,rr=g.stats(orig,True)
        for i,r in enumerate(rr):
            a=np.array(scores[name])[:,i]
            r.update(profile=name,J_mean=a.mean(),J_q10=np.quantile(a,.1),J_q90=np.quantile(a,.9))
            if name=='final':r['J_complete']=np.mean(np.array(nested_scores)[:,i])
            detail.append(r)
    fr=pd.DataFrame(repeats);ns=pd.DataFrame(nested)
    save(out/'repeats.csv',fr);save(out/'complete_repeats.csv',ns)
    pd.DataFrame(detail,columns=['profile','cluster','n','F','mean','median','q90','q95','maximum','J_mean','J_q10','J_q90','J_complete']).to_csv(out/'groups.csv',index=False)
    labels=frame[['source_line','uik']].copy()
    for name,orig in refs.items():labels[name]=pd.array([int(a) if a>=0 else None for a in orig],dtype='Int64')
    labels['status']=np.where(y<0,'не подтверждено','группа')
    labels.to_csv(out/'assignments.csv',index=False,encoding='utf-8-sig')
    primary=fr[fr.profile=='final']; fullstats=fr[fr.profile=='full']; nom=primary.nom.to_numpy()
    dist=g.distances(final);geo=g.geo(dist,detail=True)
    degrees=g.degree;universal=min(g.n,int(np.floor(np.sum(degrees>0)/np.sqrt(.9)+TOL)))/g.n
    cuts=[]
    for k in sorted({g.full,final}):
        z=g.partition(k,alg,2)
        for size in CFG['size_levels']:
            for cap in [None,10,30,100]:
                r=restrict(z,size,cap);vv,_=g.stats(r)
                bound=universal if cap is None else min(universal,np.floor((cap+np.sqrt(cap**2+8*cap*g.true/.9))/2+TOL)/g.n)
                cuts.append(dict(mask=k,m=size,cap=cap,upper=bound,**vv))
    save(out/'detail_levels.csv',cuts)
    # Maximal qualifying tree nodes give an exact best coverage for the fixed tree at this support.
    ty=g.partition(final,'tree',m);treev,_=g.stats(ty)
    all_median=np.quantile(g.v,.5,method='inverted_cdf')
    accepted=[x for x in detail if x['profile']=='final']
    pair_mean=sum(r['mean']*r['n']*(r['n']-1)/2 for r in accepted)/v['pairs'] if v['pairs'] else np.nan
    summary=dict(version='4.0',n=g.n,d=g.d,mask=final,first=first,columns=final.bit_count()+(final!=g.full),
        dimension=(g.d-1 if final==g.full else final.bit_count()),kept=[names[i] for i in parts(final,g.d)],
        pooled=[names[i] for i in parts(final^g.full,g.d)],m=m,tau=tau,**v,**geo,
        baseline=baseline,gate=gate,ari=primary.ari.mean(),ari10=primary.ari.quantile(.1),ari90=primary.ari.quantile(.9),
        ari_full=fullstats.ari.mean(),ari_complete=ns.ari.mean(),
        fixed_F_original=primary.F_original.mean(),fixed_F_perturbed=primary.F_perturbed.mean(),
        complete_F_original=ns.F_original.mean(),complete_F_perturbed=ns.F_perturbed.mean(),
        first_repeat=np.mean(nom==first),composition_repeat=np.mean(ns['mask']==final),
        decision_repeat=np.mean((ns['mask']==g.full)==(final==g.full)),
        composition_J=np.mean([(int(k)&final).bit_count()/(int(k)|final).bit_count() for k in ns['mask']]),
        stable_coverage=sum(r['n'] for r in accepted if r['J_mean']>=.5)/g.n,
        median_global=all_median,within_mean=pair_mean,within_to_global=pair_mean/all_median if all_median else np.nan,
        isolated=int((degrees==0).sum()),upper=universal,tree_optimum=treev['coverage'],
        seconds=time.perf_counter()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    dump(out/'summary.json',summary)
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('file',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('--min-size',type=int,default=CFG['min_size']);ap.add_argument('--tau',type=float,default=CFG['tau'])
    ap.add_argument('--raw-election',choices=['дума','президент']);ap.add_argument('--region')
    a=ap.parse_args()
    if a.min_size<2 or not 0<a.tau<=1:ap.error('min-size >= 2 and 0 < tau <= 1 required')
    if a.raw_election:
        import tempfile
        sys.path.insert(0,str(ROOT.parent))
        from audit import audit,write_rows
        if not a.region:ap.error('--region required for source CSV')
        _,excluded,data=audit(a.file,a.region,a.raw_election)
        with tempfile.TemporaryDirectory() as temp:
            clean=Path(temp)/'counts.csv';write_rows(clean,data);f,c,p,names=read_file(clean)
        a.out.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(excluded).to_csv(a.out/'exclusions.csv',index=False)
    else:f,c,p,names=read_file(a.file)
    if len(p)<2:ap.error('At least two valid precincts required')
    r=analyze(f,c,p,names,a.out,a.min_size,a.tau)
    dump(a.out/'input.json',dict(file=a.file.name,sha256=hashlib.sha256(a.file.read_bytes()).hexdigest()))
    print(a.file.name,r['columns'],r['k'],round(r['coverage'],4),round(r['seconds'],1),flush=True)


if __name__=='__main__':main()
