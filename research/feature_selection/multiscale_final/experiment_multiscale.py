"""Paired pilot with conditional confirmation and a matched-k diagnostic."""
from pathlib import Path
import sys
import json
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0,str(AREA/'stable_links'))
from ensemble import IDS, OUT as CACHE, load, old, quality, chance, details, data_draw, outer_seed
from assessment import assess, ORIENT, GAIN, eps, DUMA
from structure12 import evaluate_outer, key, setting
from multiscale import fit_counts, SCALES

PILOT = (5,7,19)


def observations(label,model,rep,seed,counts,k0,ref,reference=None):
    F,tree,scales,k,reason = fit_counts(counts)
    partitions = {'ward':tree.cut(k),'matched':tree.cut(k0),'control':ref}
    qs, stats, peers = {},[],{}
    for arm,y in partitions.items():
        assert len(y)==len(counts) and np.array_equal(np.unique(y),np.arange(y.max()+1))
        token=y.tobytes()
        if token not in qs:
            qs[token]=quality(F,y)
        row=dict(id=label,model=model,rep=rep,seed=seed,arm=arm,k=int(y.max()+1),**qs[token])
        if reference is not None:
            ar,J,_=chance(reference[arm],y,114500+rep)
            row.update(ari=ar,J=J.mean(),weak=(J<.5).mean())
            peers[arm]=J
        stats.append(row)
    for r in scales:
        r.update(id=label,model=model,rep=rep,selected=(r['k']==k),reason=reason)
    for metric in ('c10','bigq','sil','worst','unjustified'):
        assert np.isclose(next(r[metric] for r in scales if r['selected']),stats[0][metric],equal_nan=True)
    return F,tree,partitions,scales,stats,peers


def neighbour_jaccard(y,z):
    a=np.bincount(y)
    b=np.bincount(z)
    overlap=np.bincount(y*len(b)+z,minlength=len(a)*len(b)).reshape(len(a),len(b))
    return np.max(overlap/(a[:,None]+b-overlap),axis=1)


def run_file(i,stage):
    if i not in (PILOT if stage=='pilot' else IDS):
        raise ValueError('Outside authorized cohort')
    start=time.monotonic()
    keys,counts,names,*_=load(i)
    p=CACHE/str(i)/'ensemble'
    with np.load(p/'native.npz') as arch:
        np.testing.assert_array_equal(keys.source_line,arch['source_line'])
        cfg=str(arch['alg']),int(arch['k'])
        F,tree,labels,scales,stats,_=observations(i,'native',-1,0,counts,cfg[1],arch['y'])
    peers={arm:{m:[] for m in ['hyper','multi']} for arm in labels}
    outer=[]
    for h,m in enumerate(['hyper','multi']):
        for j in range(4,8 if stage=='pilot' else 16):
            seed=outer_seed(i,m,j) if stage=='pilot' else 1962080000+1000*i+100000*h+j
            x=data_draw(counts,names,seed,m)
            if stage=='pilot':
                with np.load(p/f'{m}_{j}.npz') as ar:
                    assert seed==int(ar['outer'])
                    k0=int(ar['k']);y0=ar['y']
            else:
                canon,_=old.canonical(x,names)
                grid,labs=evaluate_outer(canon,cfg)
                chosen=key(setting(grid)[0]);k0=chosen[1];y0=labs[chosen]
            result=observations(i,m,j,seed,x,k0,y0,labels)
            scales.extend(result[3]);outer.extend(result[4])
            for arm,vec in result[5].items():
                peers[arm][m].append(vec)
            del result
    outer=pd.DataFrame(outer)
    if stage=='pilot':
        saved=pd.read_csv(CACHE/str(i)/'outer.csv').query("arm=='control' and rep<8")
        ix=['model','rep']
        cols=['ari','J','weak','k','q','c10','sil','unjustified','worst']
        np.testing.assert_allclose(outer.query("arm=='control'").set_index(ix).sort_index()[cols],saved.set_index(ix).sort_index()[cols],atol=1e-12)
    assignments=[];groups=[];profiles=[]
    for arm,y in labels.items():
        averages={m:np.mean(v,axis=0) for m,v in peers[arm].items()}
        tables=details(counts,F,y,names,keys,averages,arm)
        g=tables['groups'].copy()
        if arm!='control':
            k=y.max()+1
            nodes=tree.frontiers[k]
            g['birth']=tree.height[nodes];g['death']=tree.death[nodes]
            for col,adj in [('coarser',[s for s in SCALES if s<k]),('finer',[s for s in SCALES if k<s<len(y)])]:
                if adj:
                    t=max(adj) if col=='coarser' else min(adj)
                    g[col+'_k']=t;g[col+'_J']=neighbour_jaccard(y,tree.cut(t))
        assignments.append(tables['assignments'].assign(id=i))
        groups.append(g.assign(id=i));profiles.append(tables['profiles'].assign(id=i))
    folder=HERE/stage/str(i);folder.mkdir(parents=True,exist_ok=True)
    for name,df in dict(native=pd.DataFrame(stats),outer=outer,scales=pd.DataFrame(scales),
                        assignments=pd.concat(assignments),groups=pd.concat(groups),profiles=pd.concat(profiles)).items():
        df.to_csv(folder/(name+'.csv'),index=False)
    print(stage,i,len(counts),round(time.monotonic()-start,1),flush=True)


def pilot_gate(native,draws,arm):
    a,b=native.loc[arm],native.loc['control']
    slack={f:eps(b[f]) if f in ('q','worst') else .02 for f in ORIENT}
    fails=[f for f,sign in ORIENT.items() if f in native and sign*(a[f]-b[f]) < -slack[f]-1e-12]
    if a.k>b.k:fails.append('k')
    wins=set(GAIN); model_fails=[]
    for m,part in draws.groupby('model'):
        x,y=(part[part.arm==v].set_index('rep').sort_index() for v in (arm,'control'))
        assert x.index.equals(y.index) and len(x)==4
        gains={f:sign*(x[f]-y[f]).mean() for f,sign in ORIENT.items()}
        model_fails.extend(m+'_'+f for f,v in gains.items() if v < -slack[f]-1e-12)
        if x.k.mean()>y.k.mean()+1e-12:model_fails.append(m+'_k')
        wins&={f for f,target in GAIN.items() if gains[f]>=target-1e-12}
    return dict(passes=bool(wins and not(fails or model_fails)),gain_targets=','.join(sorted(wins)),
                native_failures=','.join(fails),model_failures=','.join(model_fails))


def assess_stage(stage,ids):
    rows=[]
    for i in ids:
        path=HERE/stage/str(i)
        n=pd.read_csv(path/'native.csv').set_index('arm');r=pd.read_csv(path/'outer.csv')
        for arm in ['ward','matched']:
            g=pilot_gate(n,r,arm) if stage=='pilot' else assess(n,r,arm,'control')[0]
            rows.append(dict(id=i,**(g|{'arm':arm})))
    frame=pd.DataFrame(rows)
    frame.to_csv(HERE/stage/'gates.csv',index=False)
    return frame.query("arm=='ward'")


def main():
    for i in PILOT: run_file(i,'pilot')
    pilot=assess_stage('pilot',PILOT)
    launch=bool(pilot.passes.any())
    decision={'confirmation':launch,'president':'control','duma':'control'}
    if launch:
        for i in IDS: run_file(i,'confirmation')
        gates=assess_stage('confirmation',IDS)
        for key_name,sub in [('duma',gates[gates.id.isin(DUMA)]),('president',gates[~gates.id.isin(DUMA)])]:
            if sub.passes.sum()>=3 and sub.mean_harm.eq('').all():
                decision[key_name]='ward'
    (HERE/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(decision)

if __name__=='__main__':main()
