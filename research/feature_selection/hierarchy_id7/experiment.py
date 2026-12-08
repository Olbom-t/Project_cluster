"""One registered local tree per soft macrogroup, on ID 7 only."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

HERE = Path(__file__).resolve().parent
SOFT = HERE.parent / 'soft_full'
sys.path.insert(0, str(SOFT))
from experiment_soft import (load, old, quality, chance, details, margins,
                             data_draw, outer_seed, fit_counts, CACHE, pilot_gate)


def hierarchy(F, counts, macro):
    profiles = counts / counts.sum(1, keepdims=True)
    leaves = np.empty(len(F), dtype=object)
    log = []

    def visit(node, members, path):
        idx = members[node.pre_order()]
        D = F[np.ix_(idx, idx)]
        parent = np.quantile(squareform(D, checks=False), .95) if len(idx)>1 else 0
        record = dict(path=path, n=len(idx), q95=parent)
        log.append(record)
        leaves[idx] = path
        if parent <= .1 or node.is_leaf() or min(node.left.count, node.right.count)<12:
            record['decision'] = 'target or minimum size'
            return
        sons = [node.left, node.right]
        sons.sort(key=lambda c: members[c.pre_order()].min())
        groups = [members[c.pre_order()] for c in sons]
        pairs = [squareform(F[np.ix_(g,g)], checks=False) for g in groups]
        worst = max(np.quantile(v,.95) for v in pairs)
        pooled = np.quantile(np.concatenate(pairs),.95)
        centers = [profiles[g].mean(0) for g in groups]
        contrast = np.abs(centers[0]-centers[1]).sum()/2
        sil = silhouette_score(D,np.isin(idx,groups[0]),metric='precomputed')
        record.update(worst_child=worst, pooled=pooled, contrast=contrast, local_sil=sil)
        split = worst <= parent+1e-12 and parent-pooled >= .01-1e-12 and contrast>=.02 and sil>0
        record['decision'] = 'split' if split else 'local gate'
        if split:
            for j, child in enumerate(sons,1):
                visit(child,members,path+'.'+str(j))

    for h in np.unique(macro):
        members = np.flatnonzero(macro==h)
        condensed = squareform(F[np.ix_(members,members)],checks=False)
        root = to_tree(linkage(np.sqrt(condensed),method='ward'))
        visit(root,members,str(h+1))
    return leaves,log


def at_depth(paths, depth):
    return np.unique(['.'.join(p.split('.')[:depth]) for p in paths],return_inverse=True)


def run():
    keys,x,names,*_ = load(7)
    assert x.shape==(4103,14)
    folder=SOFT/'pilot/7'
    saved=pd.read_csv(folder/'assignments.csv').query("arm=='soft'")
    np.testing.assert_array_equal(keys.source_line,saved.source_line)
    rows=[]; logs=[]; reference={}; peers={}; group_paths={}
    for model,rep in [('native',-1)]+[(m,j) for m in ['hyper','multi'] for j in range(4,8)]:
        native=model=='native'
        seed=0 if native else outer_seed(7,model,rep)
        raw=x if native else data_draw(x,names,seed,model)
        if native:
            F=old.exact_matrix(x,old.atom(14))
            macro=saved.group.to_numpy()-1
            base_F=F
        else:
            F,fit=fit_counts(raw)
            macro=fit.labels
        leaf,log=hierarchy(F,raw,macro)
        logs.extend(dict(r,model=model,rep=rep) for r in log)
        if native:
            depth=max(p.count('.')+1 for p in leaf)
        parts={}
        for d in range(1,depth+1):
            paths,y=at_depth(leaf,d)
            parts[f'L{d}']=y
            if native:
                group_paths[f'L{d}']=paths
        paths,y=np.unique(leaf,return_inverse=True)
        parts['terminal']=y
        if native:
            group_paths['terminal']=paths
        arcname='native' if native else f'{model}_{rep}'
        with np.load(CACHE/'7/ensemble'/f'{arcname}.npz') as arc:
            if not native:
                assert int(arc['outer'])==seed
            parts['standard']=arc['y']
            parts['matched']=old.fit(F,(str(arc['alg']),len(paths)))[0]
        memo={}
        for arm,y in parts.items():
            token=y.tobytes()
            if token not in memo:
                memo[token]=dict(k=len(np.unique(y)),median_margin=np.median(margins(F,y)),**quality(F,y))
            row=dict(model=model,rep=rep,seed=seed,arm=arm,**memo[token])
            if native:
                reference[arm]=y
                peers[arm]={'hyper':[],'multi':[]}
            else:
                ari,J,_=chance(reference[arm],y,114500+rep)
                peers[arm][model].append(J)
                row.update(ari=ari,J=J.mean(),weak=(J<.5).mean())
            rows.append(row)
        print(model,rep,len(paths),flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'levels.csv',index=False)
    pd.DataFrame(logs).to_csv(HERE/'splits.csv',index=False)
    native=df.query("model=='native'").set_index('arm').rename(index={'matched':'control'})
    draws=df.query("model!='native'").replace({'arm':{'matched':'control'}})
    gate=pilot_gate(native,draws,'terminal')
    means=df.groupby(['model','arm']).mean(numeric_only=True)
    macro_gain=any(
        all(s*(means.loc[(m,'terminal'),field]-means.loc[(m,'L1'),field])>=target-1e-12
            for m in ['native','hyper','multi']) for field,s,target in [('q',-1,.01),('c10',1,.05)])
    (HERE/'decision.json').write_text(json.dumps(dict(gate,macro_gain=macro_gain,recommend=bool(gate['passes'] and macro_gain)),indent=2))
    tables={key:[] for key in ['assignments','groups','profiles']}
    for arm,paths in group_paths.items():
        r={m:np.mean(v,axis=0) for m,v in peers[arm].items()}
        out=details(x,base_F,reference[arm],names,keys,r,arm)
        for key in tables:
            t=out[key].copy()
            t['path']=paths[t.group.to_numpy()-1]
            tables[key].append(t)
    for key,frames in tables.items():
        pd.concat(frames).to_csv(HERE/(key+'.csv'),index=False)
    # Archived replays verify identity of the reconstructed macro partitions' metrics.
    before=pd.read_csv(folder/'outer.csv').query("arm=='soft'").sort_values(['model','rep'])
    after=df.query("model!='native' and arm=='L1'").sort_values(['model','rep'])
    np.testing.assert_allclose(before[['ari','J','q','k']],after[['ari','J','q','k']],atol=1e-10)


if __name__=='__main__':
    run()
