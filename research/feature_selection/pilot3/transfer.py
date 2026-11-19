"""Frozen evaluation of the full profile and a global-loss shortlist with local/cluster checks."""
import platform
import resource
from study import *
from scipy.stats import rankdata


def bank(p):
    n,d=p.shape; full=(1<<d)-1
    if d==4:
        return [mask(s) for m in (2,1) for s in combinations(range(d),m)]
    # Exact mean for each trial residual, using sorted one-dimensional coefficients.
    weights=(2*np.arange(1,n+1)-n-1)/(n*(n-1)/2)
    deviations=np.sort(p,axis=0).T@weights
    def mean_loss(r):
        vals=p[:,r].sum(axis=1)
        return (deviations[list(r)].sum()-np.sort(vals)@weights)/2
    rest=min(combinations(range(d),2),key=lambda r:(round(mean_loss(r),12),r))
    sequence=[full^mask(rest)]
    while len(rest)<d-1:
        options=[tuple(sorted((*rest,j))) for j in range(d) if j not in rest]
        rest=min(options,key=lambda r:(round(mean_loss(r),12),r))
        sequence.append(full^mask(rest))
    return sequence


def geometry_ok(v):
    return v['q99']<=SETTINGS['geometry_max_q99']+TOL and np.isfinite(v['risk']) and v['risk']<=SETTINGS['geometry_max_false']+TOL and v['near_01']>=SETTINGS['min_local_in_band']-TOL


def base_ok(v,b,n):
    return (v['coverage']>=b['coverage']-SETTINGS['max_absolute_coverage_drop']-TOL and v['F']>=b['F']-SETTINGS['max_absolute_pair_fraction_drop']-TOL
            and v['singletons']<=b['singletons']+SETTINGS['max_extra_singleton_fraction']*n+TOL)


def fit(p, include_all=False, extra=()):
    ref=graph(p);n,d=p.shape;full=2**d-1
    models={}; summaries={}
    sequence=bank(p)
    def run(k, force):
        s=parts(k,d);dist=ref.dist if k==full else tv(aggregate(p,s))
        if not force:
            # Necessary geometry checks; any violation is exact, including the discrete quantile.
            loss=ref.dist-dist
            if np.sum(loss>SETTINGS['geometry_max_q99']+TOL)>len(loss)-int(np.ceil(len(loss)*.99)):return 'monotone'
            near=dist<=TAU+TOL
            if not near.any() or np.sum(near & (ref.dist>TAU+TOL))>SETTINGS['geometry_max_false']*near.sum()+TOL:return 'monotone'
        if k==full:
            true=int((dist<=TAU+TOL).sum())
            met=dict(mean=0.,q95=0.,q99=0.,maximum=0.,false=0,called=true,true=true,
                     recall=1. if true else np.nan,risk=0. if true else np.nan,nearest_exact=1.,
                     near_tie=1.,near_01=1.,near_05=1.,excess=0.)
        else:met=metrics(ref,dist)
        if not force and not geometry_ok(met):return False
        y=adaptive(tree_view(dist,ref),ref)
        srow,_=quality(y,ref)
        models[k]=y;summaries[k]=dict(**met,**srow,mask=k,m=k.bit_count(),columns=k.bit_count()+(k!=full))
        return True
    run(full,True)
    for k in sequence:
        ok=run(k,include_all or k in extra)
        if ok=='monotone' and d!=4 and not include_all:
            # The next residual is a superset. Local overlap alone never prunes a branch.
            break
    for k in extra:
        if k not in models:run(k,True)
    eligible=[k for k in sequence if k in summaries and geometry_ok(summaries[k]) and base_ok(summaries[k],summaries[full],n)]
    choice=min(eligible,key=lambda k:(k.bit_count(),-summaries[k]['coverage'],-summaries[k]['near_01'],summaries[k]['mean'],k)) if eligible else full
    return ref,summaries,models,choice


def lower(delta):
    a=np.asarray(delta);rng=np.random.default_rng(SETTINGS['bootstrap_seed'])
    sim=a[rng.integers(len(a),size=(SETTINGS['bootstrap_repeats'],len(a)))].mean(1)
    return np.quantile(sim,.05),np.quantile(sim,.95)


def assess(trials):
    # Conditional paired simulation, the bands refer only to the ballot thinning model.
    ari=lower(trials.ari_ch-trials.ari_full)
    cov=lower(trials.coverage_ch-trials.coverage_full)
    hom=lower(trials.F_ch-trials.F_full)
    return dict(same=float(trials.same.mean()),ari_low=ari[0],ari_high=ari[1],coverage_low=cov[0],
                coverage_high=cov[1],F_low=hom[0],F_high=hom[1],
                accepted=bool(trials.same.mean()>.5 and ari[0]>=-SETTINGS.get('max_ari_drop',.02)-TOL and cov[0]>=-SETTINGS['max_absolute_coverage_drop']-TOL and hom[0]>=-SETTINGS['max_absolute_pair_fraction_drop']-TOL))


def evaluate(file,key,tables):
    cfg=json.loads((HERE/'protocol.json').read_text())
    reps=cfg['repeats']
    entry=time.perf_counter()
    f,counts,p,names=read_file(tables/file);n,d=p.shape;full=2**d-1
    out=HERE/'transfer'/key;out.mkdir(parents=True,exist_ok=True)
    ref,score,models,choice=fit(p,True)
    full_label=models[full];challenge=models[choice]
    save(out/'original_options.csv',list(score.values()))
    rows=[]; jacc={m:[] for m in {choice,full}}
    for r in range(reps):
        q=draw(counts,cfg['ballot_fraction'],cfg['replicate_offset']+r)
        g,vals,labels,sel=fit(q,False,{choice})
        for k in jacc:jacc[k].append(best_overlap(models[k],labels[k]))
        rows.append(dict(rep=r,trial=sel,same=sel==choice,jaccard=(sel&choice).bit_count()/(sel|choice).bit_count(),
            ari_ch=adjusted_rand_score(challenge,labels[choice]),ari_full=adjusted_rand_score(full_label,labels[full]),
            ari_reselect=adjusted_rand_score(challenge,labels[sel]),F_ch=vals[choice]['F'],F_full=vals[full]['F'],
            coverage_ch=vals[choice]['coverage'],coverage_full=vals[full]['coverage']))
    tr=pd.DataFrame(rows)
    check=assess(tr);final=choice if check['accepted'] else full
    loo=[choice if assess(tr.drop(i))['accepted'] else full for i in tr.index]
    groups=[];labels_out=f[['source_line','uik']].copy()
    for name,k in [('full',full),('challenger',choice),('final',final)]:
        labels_out[name]=models[k];_,detail=quality(models[k],ref,detail=True)
        jac=np.array(jacc[k])
        for rr in detail:
            v=jac[:,rr['cluster']]
            groups.append(dict(profile=name,mask=k,**rr,J_mean=v.mean(),J_q10=np.quantile(v,.1),J_q90=np.quantile(v,.9)))
    save(out/'groups.csv',groups);save(out/'labels.csv',labels_out);save(out/'repeats.csv',rows)
    stage=score[final];bt=score[full];ar=tr.ari_ch if final==choice else tr.ari_full
    deg=edge_list(ref,TAU)[2];ceiling=min(n,int(np.floor((deg>0).sum()/np.sqrt(.9)+TOL)))/n
    summary=dict(file=file,n=n,d=d,final=final,challenge=choice,initial=full,
        selected=[names[i] for i in parts(final,d)],pooled=[names[i] for i in parts(full^final,d)],
        **stage,**check,loo_final_same=np.mean(np.array(loo)==final),candidate_jaccard=tr.jaccard.mean(),
        ari=ar.mean(),ari_sd=ar.std(),ari_q10=ar.quantile(.1),ari_q90=ar.quantile(.9),ari_full=tr.ari_full.mean(),
        full_k=bt['k'],full_coverage=bt['coverage'],full_F=bt['F'],full_singletons=bt['singletons'],
        degree_ceiling=ceiling,within_tree_reaches_80=bool(bt['coverage']>=.8),
        seconds=time.perf_counter()-entry,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        file_sha256=hashlib.sha256((tables/file).read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=lambda x:x.item()))
    print(key,n,choice,final,round(summary['seconds'],1),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);ap.add_argument('key')
    args=ap.parse_args()
    index=pd.read_csv(HERE.parent/'inventory.csv')
    files={f"{i+1:02d}":r.source for i,r in index.iterrows()}
    evaluate(files[args.key],args.key,args.tables)
