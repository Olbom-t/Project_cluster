"""Independently verify the geometry, resource receipts, membership and acceptance for each array."""
from study import *
from transfer import assess


def eligibility(z,b,n):
    return {'q99':z.q99<=.01+TOL, 'risk':z.risk<=.1+TOL,'local':z.near_01>=.9-TOL,
            'coverage':z.coverage>=b.coverage-.01-TOL,'F':z.F>=b.F-.01-TOL,'singletons':z.singletons<=b.singletons+.01*n+TOL}


def verify(tables,revision=False):
    results_root=HERE/'revision31' if revision else HERE
    cfg=json.loads((results_root/'protocol.json').read_text())
    config_hash=hashlib.sha256((results_root/'protocol.json').read_bytes()).hexdigest()
    manifest=pd.read_csv(HERE.parent/'inventory.csv')
    seal=json.loads((HERE/'transfer'/'freeze.json').read_text())
    for name,sha in seal['inputs'].items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==sha
    audit=[];gates=[];contrast=[];votes=[]
    for i,entry in manifest.iterrows():
        key=f'{i+1:02d}';out=results_root/'transfer'/key
        f,c,p,names=read_file(tables/entry.source);n,d=p.shape;full=2**d-1
        res=json.loads((out/'summary.json').read_text())
        assert n==entry.kept==res['n'] and res['protocol_sha256']==config_hash
        assert hashlib.sha256((tables/entry.source).read_bytes()).hexdigest()==res['file_sha256']
        labels=pd.read_csv(out/'labels.csv');assert list(labels.uik)==list(f.uik) and list(labels.source_line)==list(f.source_line)
        assert labels.uik.is_unique
        z=pd.read_csv(out/'original_options.csv');base=z[z['mask']==full].iloc[0];red=z[z['mask']!=full]
        assert len(red)==(10 if d==4 else d-2)
        cond=eligibility(red,base,n);passed=np.ones(len(red),bool)
        for name,ok in cond.items():
            passed &= ok.to_numpy()
            gates.append(dict(id=key,region=entry.region,election=entry.election,condition=name,
                             tested=len(red),independent=int(ok.sum()),sequential=int(passed.sum())))
        opts=red[passed].sort_values(['m','coverage','near_01','mean','mask'],ascending=[True,False,False,True,True])
        choice=int(opts.iloc[0]['mask']) if len(opts) else full
        assert choice==res['challenge']
        trial=pd.read_csv(out/'repeats.csv');assert len(trial)==cfg['repeats'] and trial.rep.is_unique
        if revision:
            prev=HERE/'transfer'/key
            pd.testing.assert_frame_equal(trial.iloc[:20].reset_index(drop=True),pd.read_csv(prev/'repeats.csv'),check_exact=True,check_dtype=False)
            pd.testing.assert_frame_equal(z,pd.read_csv(prev/'original_options.csv'),check_exact=True)
            if (prev/'precision_80.csv').exists():
                pd.testing.assert_frame_equal(trial,pd.read_csv(prev/'precision_80.csv'),check_exact=False,check_dtype=False,atol=1e-10,rtol=0)
        decision=assess(trial)
        assert (choice if decision['accepted'] else full)==res['final']
        for mask_id,h in trial.groupby('trial'):
            votes.append(dict(id=key,region=entry.region,election=entry.election,trial_mask=mask_id,
                              selected=codes(parts(int(mask_id),d)),repeats=len(h),frequency=len(h)/len(trial)))
        ref=graph(p);groups=pd.read_csv(out/'groups.csv')
        for label,k in [('full',full),('challenger',choice),('final',res['final'])]:
            y=labels[label].to_numpy();gr=groups[groups.profile==label].sort_values('cluster')
            assert np.array_equal(np.bincount(y),gr.n.to_numpy()) and (gr.loc[gr.n==1,'F5'].isna()).all()
            assert gr.J_mean.between(0,1).all()
            q,_=quality(y,ref)
            orig=z[z['mask']==k].iloc[0]
            close=(gr.n>=2)&(gr.F5>=.9-TOL)
            assert np.isclose(q['coverage'],gr.loc[close,'n'].sum()/n) and np.isclose(orig.coverage,q['coverage'])
            w=gr.n*(gr.n-1)/2
            assert np.isclose(q['F'],(gr.F5*w).sum()/w.sum())
            contrast.append(dict(id=key,profile=label,weighted_by_pairs=q['F'],
                                 weighted_by_precinct=np.average(gr.loc[gr.n>1,'F5'],weights=gr.loc[gr.n>1,'n'])))
        # Re-derive the loss for every published candidate in batches from signed omitted masses.
        rng=np.random.default_rng(SEED)
        a=rng.integers(n,size=4096);b=rng.integers(n,size=4096);keep=a!=b;a,b=a[keep],b[keep]
        diff=p[a]-p[b];true=np.abs(diff).sum(1)/2
        for r in z.itertuples():
            s=parts(r.mask,d);rest=parts(full^r.mask,d);v=diff[:,rest]
            loss=np.minimum(v.clip(min=0).sum(1),(-v).clip(min=0).sum(1))
            cc=aggregate(p,s);red_dist=np.abs(cc[a]-cc[b]).sum(1)/2
            assert np.allclose(true-red_dist,loss,atol=1e-12)
        candidates=[res['final'],choice]
        for k in set(candidates):
            ds=tv(aggregate(p,parts(k,d)));loss=ref.dist-ds;close=ds<=TAU+TOL
            o=z[z['mask']==k].iloc[0]
            assert np.isclose(loss.mean(),o['mean']) and np.isclose(np.quantile(loss,.99,method='inverted_cdf'),o.q99)
            assert np.all(loss>=-1e-12) and int((close&(ref.dist>TAU+TOL)).sum())==o.false
        audit.append(dict(id=key,n=n,pairs=len(ref.dist),tested=len(z),groups=int(groups.shape[0]),repeats=len(trial),
                       final=res['final'],ok=True))
    save(results_root/'gate_counts.csv',gates);save(results_root/'homogeneity_weights.csv',contrast);save(results_root/'reselection_counts.csv',votes)
    save(results_root/'verification.csv',audit)
    print('verified',len(audit),'arrays',sum(i['n'] for i in audit),'precincts')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);ap.add_argument('--revision',action='store_true');args=ap.parse_args();verify(args.tables,args.revision)
