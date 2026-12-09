from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
from tv_tree import fit,cut
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'robust_code'
sys.path.insert(0,str(BASE))
from noise_tree import fit as first
sys.path.insert(0,str(HERE.parent/'soft_full'))
from experiment_soft import load,old,quality,margins,chance,data_draw,outer_seed,CACHE,details
def main():
    keys,x,names,*_=load(7)
    archive=pd.read_csv(BASE/'7/comparison.csv')
    records=[]; refs={}; peers={m:[] for m in ['hyper','multi']}
    for m,j in [('native',-1)]+[(m,j) for m in peers for j in range(4,8)]:
        native=m=='native'
        seed=0 if native else outer_seed(7,m,j)
        raw=x if native else data_draw(x,names,seed,m)
        F=old.exact_matrix(raw,old.atom(x.shape[1]))
        y,nodes=fit(raw,F)
        if native:
            prev=pd.read_csv(BASE/'7/assignments.csv')
            np.testing.assert_array_equal(prev.source_line,keys.source_line)
            old_y=prev.group.to_numpy()-1
            prev_nodes=json.loads((BASE/'7/tree.json').read_text())
            baseF=F
            (HERE/'tree.json').write_text(json.dumps(nodes,indent=1))
        else:
            old_y,prev_nodes=first(raw)
        k=min(y.max(),old_y.max())+1
        arcname='native' if native else f'{m}_{j}'
        with np.load(CACHE/'7/ensemble'/f'{arcname}.npz') as ac:
            matched=old.fit(F,(str(ac['alg']),int(k)))[0] if ac['k']!=k else ac['y']
        cache={}
        for arm,lab in [('tv',y),('tv_equal',cut(y,nodes,k)),('old_equal',cut(old_y,prev_nodes,k)),('control_equal',matched)]:
            if native:refs[arm]=lab
            token=lab.tobytes(),refs[arm].tobytes()
            if token not in cache:
                gap=margins(F,lab)
                Q=dict(**quality(F,lab),median_margin=np.median(gap[np.isfinite(gap)]))
                J=None
                if not native:
                    ar,J,_=chance(refs[arm],lab,114500+j)
                    Q.update(ari=ar,J=J.mean(),weak=(J<.5).mean())
                cache[token]=Q,J
            Q,J=cache[token]
            if arm=='tv' and J is not None:peers[m].append(J)
            records.append(dict(arm=arm,model=m,rep=j,seed=seed,k=len(np.unique(lab)),**Q))
        print(m,j,y.max()+1,k,flush=True)
    table=details(x,baseF,refs['tv'],names,keys,{m:np.mean(v,axis=0) for m,v in peers.items()},'tv')
    for f in ['groups','profiles','assignments']:table[f].to_csv(HERE/(f+'.csv'),index=False)
    cols=list(records[0])+['ari','J','weak']
    pd.concat([pd.DataFrame(records),archive[cols]]).to_csv(HERE/'comparison.csv',index=False,na_rep='NA')
if __name__=='__main__':main()
