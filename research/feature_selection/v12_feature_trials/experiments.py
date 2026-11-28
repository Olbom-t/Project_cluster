from common_fs import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import shutil,pickle,hashlib
CACHE=ROOT/'scratch_cache';CACHE.mkdir(exist_ok=True)
def prepare(i,f,c,names):
    path=CACHE/f'{i}.pkl';canon,order=old.canonical(c,names)
    if path.exists():
        with path.open('rb') as stream:ref,labels,meta,t_bank,t_rank=pickle.load(stream)
        return canon,order,ref,labels,meta,t_bank,t_rank
    rows,labels=evaluate(canon);ref=setting(rows)[0];labels={key(ref):labels[key(ref)]}
    if i<100:
        source=real_dir(i);meta=pd.read_csv(source/f'B_screen/{i:02}.csv',dtype={'s':str}).to_dict('records')
        for z in meta:z['s']=old.backmap(old.spec(z['s']),order)
        assert set(legacy_rank(meta))=={old.backmap(old.spec(s),order) for s in pd.read_csv(source/f'B_candidates/{i:02}.csv',dtype={'s':str}).s}
        assert np.array_equal(labels[key(ref)]+1,pd.read_csv(source/f'labels/{i:02}.csv').full)
        t_bank=t_rank=np.nan
    else:
        start=time.perf_counter();checked,short,_=old.search(canon)
        bank=[s for s in (checked if canon.shape[1]<=6 else short) if 0<old.coords(s,canon.shape[1])<canon.shape[1]-1]
        t_bank=time.perf_counter()-start;start=time.perf_counter()
        meta=pilot_rows(canon,ref,bank);legacy_rank(meta);t_rank=time.perf_counter()-start
    with path.open('wb') as stream:pickle.dump((ref,labels,meta,t_bank,t_rank),stream)
    return canon,order,ref,labels,meta,t_bank,t_rank
def perform(i,arm):
    start=time.perf_counter();f,c,names,truth,z=load(i);d=c.shape[1]
    a,order,ref,labels,meta,bank_time,screen_time=prepare(i,f,c,names)
    base=labels[key(ref)];bwin=legacy_rank(meta);bank=sorted({v['s'] for v in meta})
    directory=storage(i,arm);feat.OUT=study.OUT=directory
    code=f'{i:02}';study.save('labels',code,f.assign(full=base+1))
    def ext(s):return old.name(old.remap(s,order))
    source=None;orig_len=len(bank);added={};rt=time.perf_counter()
    if arm=='B0':
        winners=bwin
        if i<100:source=real_dir(i)
    elif arm=='R':
        risk=risks(a,bank);winners=sorted(sorted(bank,key=lambda s:(risk[s][0],s))[:len(bwin)])
        risk_time=time.perf_counter()-rt
        study.save('risk',code,[dict(s=ext(s),risk=r[0],SE=r[1],old_finalist=s in bwin,risk_finalist=s in winners) for s,r in risk.items()])
    elif arm=='L':
        extra_bank=extra(a);added={s:v for s,v in extra_bank.items() if s not in set(bank) and 0<old.coords(s,d)<d-1}
        meta=meta+pilot_rows(a,ref,added) if added else meta
        bank=sorted({v['s'] for v in meta});winners=legacy_rank(meta)
        study.save('neighbors',code,[dict(s=ext(s),op=k,already_present=s not in added,finalist=s in winners) for s,k in extra_bank.items()])
    else:
        metric=(a/a.sum(1,keepdims=True));v=metric.mean(0) if arm=='mean' else metric.var(0)
        j,h=np.argsort(v,kind='stable')[:2];g=1<<int(j);k=1<<int(h)
        winners=[tuple(sorted(set(old.atom(d))-{g,k}|{g+k}))]
    nom_time=time.perf_counter()-rt
    if arm!='B0':
        for earlier in (['B0'] if arm in ('R','L') else ['B0','R','L','mean'] if arm=='variance' else ['B0','R','L']):
            path=storage(i,earlier)/'B_candidates'/f'{code}.csv'
            if path.exists() and set(pd.read_csv(path,dtype={'s':str}).s)=={ext(s) for s in winners}:
                source=storage(i,earlier);break
    t1=time.perf_counter()
    if source is not None:
        for folder,suffix in [('B_candidates',''),('B_choices',''),('B_labels','_adaptive'),('B_labels','_fixed')]:
            p=directory/folder/f'{code}{suffix}.csv';p.parent.mkdir(exist_ok=True);shutil.copy2(source/folder/p.name,p)
    else:
        old.data=lambda code:(f,c,names)
        feat.run(i,prepared=(ref,labels,winners,meta))
    confirm_time=time.perf_counter()-t1
    y=pd.read_csv(directory/'B_labels'/f'{code}_adaptive.csv');assert f[['source_line','uik']].equals(y[['source_line','uik']])
    choice=read('B_choices',i,arm).query("mode=='adaptive'").iloc[0]
    s=old.spec(choice.s);cand=read('B_candidates',i,arm)
    a11={}
    if arm=='B0' and truth is not None:
        geom=old.Pipeline(c,names);selected=geom.run(assignments_only=True)['A'][0];a11=dict(A=old.name(geom.external(selected)),A_dim=old.coords(selected,d))
    rec=dict(file=i,arm=arm,n=len(c),d=d,bank=orig_len if arm!='L' else len(bank),added=len(added),original_nom=len(bwin),nom=len(winners),
             new_nom=len(set(winners)-set(bwin)),base_alg=ref['alg'],base_k=ref['k'],base_Q=ref['q'],base_C=ref['c10'],
             s=choice.s,dim=choice.dim,reduced=choice.reduced,alg=choice.alg,k=choice.k,Q=choice.q,C=choice.c10,ARI_base=old.overlap(base,y.label.to_numpy()-1)[0],
             cluster_pass=cand.cluster.sum(),absolute_pass=cand.absolute.sum(),NI_pass=(cand.status=='NI').sum(),accepted=cand.accept.sum(),
             bank_seconds=bank_time,B0_screen_seconds=screen_time,nom_seconds=(risk_time if arm=='R' else nom_time),confirm_seconds=confirm_time,
             reused=source is not None,seconds=time.perf_counter()-start,**a11)
    if truth is not None:
        rec['sc']=(i-100)//6;rec['rep']=(i-100)%6
        latent=np.column_stack([truth[:,[j for j in range(d) if m>>j&1]].sum(1) for m in s])
        rec['latent_loss']=(pdist(truth,'cityblock')-pdist(latent,'cityblock')).max()/2
        rec['true_ARI']=adjusted_rand_score(z,y.label) if z is not None else np.nan
        rec['base_true_ARI']=adjusted_rand_score(z,base) if z is not None else np.nan
        rec['harm']=bool(rec['latent_loss']>.02+1e-12 or rec['true_ARI']<rec['base_true_ARI']-.02)
    study.save('summary',code,[rec]);return i
def run(arm):
    todo=[i for i in IDS if not (storage(i,arm)/'summary'/f'{i:02}.csv').exists()]
    with ProcessPoolExecutor(2) as pool:
        for job in as_completed([pool.submit(perform,i,arm) for i in todo]): print(arm,job.result(),flush=True)
if __name__=='__main__':
    for arm in sys.argv[1:] or ['B0','R','L','mean','variance']:run(arm)
