"""Run the registered pilot and, only if warranted, the single confirmatory arm."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0,str(AREA/'multiscale_final'))
from experiment_multiscale import (PILOT, IDS, CACHE, load, old, quality, chance, details,
    data_draw, outer_seed, assess, pilot_gate, DUMA, evaluate_outer, key, setting)
from dimension_fit import margins
from fuzzy_tv import fit_counts


def run_file(i,stage):
    if i not in (PILOT if stage=='pilot' else IDS):
        raise ValueError('Outside authorized cohort')
    start = time.monotonic()
    keys,x,names,*_ = load(i)
    p = CACHE/str(i)/'ensemble'
    with np.load(p/'native.npz') as arc:
        np.testing.assert_array_equal(keys.source_line,arc['source_line'])
        cfg = str(arc['alg']),int(arc['k'])
        y0 = arc['y']
    native_F, native_fit = fit_counts(x)
    soft_labels = native_fit.labels
    reference = {'soft':soft_labels,'control':y0}
    pilot_dir = AREA/'multiscale_final/pilot'/str(i)
    native = [dict(arm='soft',**native_fit.metrics)]
    if stage=='pilot':
        base = pd.read_csv(pilot_dir/'native.csv').query("arm=='control'").iloc[0].to_dict()
        archived_draws = pd.read_csv(pilot_dir/'outer.csv').query("arm=='control'").set_index(['model','rep'])
        base_assign = pd.read_csv(pilot_dir/'assignments.csv').query("arm=='control'")
        np.testing.assert_array_equal(base_assign.group,y0+1)
        np.testing.assert_array_equal(base_assign.source_line,keys.source_line)
    else:
        base = dict(arm='control',k=cfg[1],**quality(native_F,y0))
    native.append(base)
    rounds, scales = [], []
    peers = {arm:{m:[] for m in ['hyper','multi']} for arm in reference}
    for model,rep in [('native',-1)]+[(m,j) for m in ('hyper','multi') for j in range(4,8 if stage=='pilot' else 16)]:
        if model=='native':
            sol = native_fit
        else:
            seed = outer_seed(i,model,rep) if stage=='pilot' else 2026081200+1000*i+100000*(model=='multi')+rep
            raw = data_draw(x,names,seed,model)
            F,sol = fit_counts(raw)
            rows = {'soft':dict(arm='soft',**sol.metrics)}
            labs = {'soft':sol.labels}
            if stage=='pilot':
                control = archived_draws.loc[model,rep].to_dict()
                assert int(control['seed'])==seed
                rounds.append(dict(control,model=model,rep=rep))
            else:
                c,_=old.canonical(raw,names)
                grid,variants=evaluate_outer(c,cfg)
                ident=key(setting(grid)[0])
                labs['control']=variants[ident]
                rows['control']=dict(arm='control',k=ident[1],**quality(F,labs['control']))
            for arm,y in labs.items():
                ari,J,_=chance(reference[arm],y,114500+rep)
                peers[arm][model].append(J)
                rounds.append(dict(**rows[arm],model=model,rep=rep,seed=seed,ari=ari,J=J.mean(),weak=(J<.5).mean()))
            del F
        scales.extend(dict(r,model=model,rep=rep,selected=(r['k']==sol.metrics['k']),rule=sol.rule) for r in sol.scales)
    out=HERE/stage/str(i)
    out.mkdir(parents=True,exist_ok=True)
    u=native_fit.membership
    assignments=[]; groups=[]; profiles=[]
    for arm,y in reference.items():
        if arm=='control' and stage=='pilot':
            a=base_assign.copy();g=pd.read_csv(pilot_dir/'groups.csv').query("arm=='control'").copy()
            pr=pd.read_csv(pilot_dir/'profiles.csv').query("arm=='control'").copy()
        else:
            reliability={m:np.mean(values,axis=0) for m,values in peers[arm].items()}
            tables=details(x,native_F,y,names,keys,reliability,arm)
            a=tables['assignments'];g=tables['groups'];pr=tables['profiles']
        if arm=='soft':
            a=a.assign(u_max=u.max(axis=1),u_second=np.sort(u,axis=1)[:,-2],confident=(u.max(axis=1)>.5)&(a.margin>0))
            proportions=x/x.sum(axis=1,keepdims=True)
            pr=pr.assign(prototype=proportions[native_fit.medoids].ravel(),
                         membership_mean=((u.T@proportions)/u.sum(axis=0)[:,None]).ravel())
            g=g.assign(prototype_line=keys.source_line.to_numpy()[native_fit.medoids],
                       confident_fraction=a.groupby('group').confident.mean().to_numpy())
        row=next(v for v in native if v['arm']==arm)
        row.update(n=len(x),median_margin=a.margin.median(),positive_margin=(a.margin>0).mean(),
                   peer_confident=((a.margin>0)&(a.J_H>=.5)&(a.J_M>=.5)).mean())
        if arm=='soft':
            row.update(majority=(a.u_max>.5).mean(),confident=a.confident.mean())
        assignments.append(a);groups.append(g);profiles.append(pr)
    for name,df in dict(native=pd.DataFrame(native),outer=pd.DataFrame(rounds),scales=pd.DataFrame(scales),
                        assignments=pd.concat(assignments),groups=pd.concat(groups),profiles=pd.concat(profiles),
                        memberships=pd.concat([keys[['source_line','uik']].reset_index(drop=True),pd.DataFrame(u,columns=[f'u_{g+1}' for g in range(u.shape[1])])],axis=1)).items():
        df.assign(id=i).to_csv(out/(name+'.csv'),index=False)
    print(i,stage,len(x),native_fit.metrics['k'],round(time.monotonic()-start,1),flush=True)


def run_stage(stage,ids):
    results=[]
    for i in ids:
        run_file(i,stage)
        p=HERE/stage/str(i)
        nat=pd.read_csv(p/'native.csv').set_index('arm').drop(columns=['rep','seed','id'],errors='ignore')
        draws=pd.read_csv(p/'outer.csv')
        if stage=='pilot':
            gate=pilot_gate(nat,draws,'soft')
        else:
            gate,intervals=assess(nat,draws,'soft','control')
            pd.DataFrame(intervals).to_csv(p/'intervals.csv',index=False)
        results.append(dict(id=i,**gate))
    gates=pd.DataFrame(results)
    gates.to_csv(HERE/stage/'gates.csv',index=False)
    return gates


if __name__=='__main__':
    pilot=run_stage('pilot',PILOT)
    launch=bool(pilot.passes.any())
    decision={'confirmation':launch,'president':'control','duma':'control'}
    if launch:
        g=run_stage('confirmation',IDS)
        for branch,sub in [('duma',g[g.id.isin(DUMA)]),('president',g[~g.id.isin(DUMA)])]:
            if sub.passes.sum()>=3 and sub.mean_harm.eq('').all():
                decision[branch]='soft'
    (HERE/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(decision)
