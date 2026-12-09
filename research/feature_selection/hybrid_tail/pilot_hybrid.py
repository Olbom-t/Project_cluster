import json
from shared import (HERE,AREA,np,pd,old,load,quality,margins,chance,details,data_draw,
                    seed,CACHE,initial,tv,cut)
from tail_tree import refine

def native_tree(path,keys):
    a=pd.read_csv(path/'assignments.csv')
    np.testing.assert_array_equal(keys.source_line,a.source_line)
    return a.group.to_numpy()-1,json.loads((path/'tree.json').read_text())

def main():
    keys,x,names,*_=load(7)
    refs={}; records=[];audit=[]; peers={'hyper':[],'multi':[]}
    for model,j in [('native',-1)]+[(m,j) for m in peers for j in range(4)]:
        nat=model=='native'
        s=0 if nat else seed(model,j)
        raw=x if nat else data_draw(x,names,s,model)
        F=old.exact_matrix(raw,old.atom(raw.shape[1]))
        if nat:
            baseF=F
            y0,t0=native_tree(AREA/'robust_code/7',keys)
            y1,t1=native_tree(AREA/'robust_tv',keys)
            control_file=CACHE/'7/ensemble/native.npz'
        else:
            y0,t0=initial(raw);y1,t1=tv(raw,F)
            control_file=HERE/'controls'/f'{model}_{j}.npz'
        yh,th,log=refine(raw,F,y0,t0)
        if nat:(HERE/'tree.json').write_text(json.dumps(th,indent=1))
        assert all(len(np.unique(y0[yh==g]))==1 for g in np.unique(yh))
        audit.extend(dict(r,model=model,rep=j) for r in log)
        if not control_file.exists():raise FileNotFoundError(f'Run controls.py first: {control_file}')
        with np.load(control_file) as arc:
            yc=arc['y']; alg=str(arc['alg'])
            if not nat: assert int(arc['seed'])==s
        k=min(len(np.unique(y)) for y in (yc,yh,y0,y1))
        partitions={'hybrid':yh,'hellinger':y0,'tv':y1,'control':yc}
        for name,y,t in [('hybrid',yh,th),('hellinger',y0,t0),('tv',y1,t1)]:
            partitions[name+'_equal']=cut(y,t,k)
        partitions['control_equal']=yc if len(np.unique(yc))==k else old.fit(F,(alg,k))[0]
        cache={}
        for arm,y in partitions.items():
            if nat:refs[arm]=y
            token=y.tobytes(),refs[arm].tobytes()
            if token not in cache:
                gap=margins(F,y)
                q=dict(**quality(F,y),median_margin=np.median(gap[np.isfinite(gap)]))
                J=None
                if not nat:
                    ar,J,_=chance(refs[arm],y,411300+j)
                    q.update(ari=ar,J=J.mean(),weak=(J<.5).mean())
                cache[token]=q,J
            q,J=cache[token]
            if not nat and arm=='hybrid':peers[model].append(J)
            records.append(dict(model=model,rep=j,seed=s,arm=arm,k=len(np.unique(y)),**q))
        print(model,j,len(np.unique(y0)),len(np.unique(yh)),flush=True)
    df=pd.DataFrame(records)
    df.to_csv(HERE/'comparison.csv',index=False,na_rep='NA')
    pd.DataFrame(audit).to_csv(HERE/'audit.csv',index=False,na_rep='NA')
    out=details(x,baseF,refs['hybrid'],names,keys,{m:np.mean(j,axis=0) for m,j in peers.items()},'hybrid')
    for f in ['groups','profiles','assignments']:out[f].to_csv(HERE/(f+'.csv'),index=False)
if __name__=='__main__': main()
