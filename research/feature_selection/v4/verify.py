"""Independent audit of every reported group, every membership and the feasibility certificates."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd
from scipy.spatial.distance import pdist
from method import *
from diagnostics import ceiling
from choose import choose
from pilot import INDEX,OLD


def main(tables):
    summary=[];checks=[];size_rows=[];allgroups=[];cases=[];profiles=[]
    for i,r in INDEX.iterrows():
        key=f'{i+1:02}';out=ROOT/'results'/key
        s=json.loads((out/'summary.json').read_text());file=tables/r.source
        f,c,p,names=read_file(file);g=Array(p);n,d=p.shape
        labels=pd.read_csv(out/'assignments.csv');assert list(labels.uik)==list(f.uik) and list(labels.source_line)==list(f.source_line)
        reps=pd.read_csv(out/'repeats.csv');nested=pd.read_csv(out/'complete_repeats.csv')
        assert len(reps)==240 and len(nested)==12
        gr=pd.read_csv(out/'groups.csv')
        for profile in ['full','first','final']:
            y=labels[profile].fillna(-1).to_numpy(int);rows=gr[gr.profile==profile]
            assert sum(rows.n)==sum(y>=0)
            for rec in rows.itertuples():
                ix=np.flatnonzero(y==rec.cluster);distance=pdist(p[ix],'cityblock')/2
                assert len(ix)==rec.n and len(ix)>=5
                actual=np.mean(distance<=.05+TOL)
                assert actual>=.9-TOL and abs(actual-rec.F)<1e-9
                assert np.allclose(np.quantile(distance,[.9,.95],method='inverted_cdf'),[rec.q90,rec.q95])
                assert np.isclose(distance.max(),rec.maximum) and 0<=rec.J_mean<=1
        y=labels.final.fillna(-1).to_numpy(int);gs=groups(y)
        pairs=np.concatenate([pdist(p[ix],'cityblock')/2 for ix in gs]) if gs else np.array([])
        for ix in gs:
            center=ix[np.argmin(g.mat[np.ix_(ix,ix)].sum(1).round(12))]
            profiles.append(dict(id=key,cluster=int(y[center]),n=len(ix),uik=f.uik.iloc[center],
                source_line=f.source_line.iloc[center],votes=json.dumps(c[center].tolist()),
                **{f'share_{j+1}':v for j,v in enumerate(p[center])}))
        if len(pairs):assert abs((pairs<=.05+TOL).mean()-s['F'])<1e-9
        assert np.sum(y>=0)==s['covered'] and s['bad']==0 and (labels.status=='не подтверждено').sum()==s['unassigned']
        assert np.all(reps.loc[reps.F_perturbed.notna(),'worst_perturbed']>=.9-TOL)
        assert np.all(nested.loc[nested.F_perturbed.notna(),'worst_perturbed']>=.9-TOL)
        old=json.loads((OLD/key/'summary.json').read_text())
        ub,ub30=ceiling(g.degree,g.true,5,30)
        decision=choose(file,out,out/'target80',.8)
        sy=s.copy()
        for field in ['kept','pooled','gate','baseline']:del sy[field]
        sy.update(id=key,region=r.region,election=r.election,old_mask=old['final'],old_coverage=old['coverage'],
                  old_F=old['F'],full_coverage=s['baseline']['coverage'],full_F=s['baseline']['F'],full_k=s['baseline']['k'],
                  largest_unqualified=0,upper_min5=ub/n,upper_cap30=ub30/n,status80=decision['general_status'],
                  pair_q90=np.quantile(pairs,.9,method='inverted_cdf') if len(pairs) else np.nan,
                  pair_q95=np.quantile(pairs,.95,method='inverted_cdf') if len(pairs) else np.nan,
                  pair_max=pairs.max() if len(pairs) else np.nan,
                  sizes=' '.join(str(len(ix)) for ix in gs),singles_fraction=0.,unassigned_fraction=(y<0).mean())
        summary.append(sy);size_rows.extend(pd.read_csv(out/'detail_levels.csv').assign(id=key).to_dict('records'))
        allgroups.extend(gr.assign(id=key).to_dict('records'))
        # A fixed graph catalogue/one fixed tree is not a proof over all partitions.
        tr=g.partition(s['mask'],'tree',5)
        for cap in [None,10,30,100]:
            b,h=ceiling(g.degree,g.true,5,cap);ga=(restrict(y,5,cap)>=0).sum();tree=(restrict(tr,5,cap)>=0).sum()
            assert max(ga,tree)<=h
            cases.append(dict(id=key,cap=cap,upper_any=b/n,upper_at_cap=h/n,graph_catalog=ga/n,exact_tree=tree/n,
                     target=.8,global_impossible=b<.8*n-TOL,cap_impossible=h<.8*n-TOL,
                     tree_impossible=tree<.8*n-TOL,graph_found=ga>=.8*n-TOL))
        checks.append(dict(id=key,n=n,k=len(gs),pairs=len(pairs),min_F=s['worst'],fixed_repeats=80,complete_repeats=12,
                           sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    for name,rows in [('summary',summary),('detail_levels',size_rows),('all_groups',allgroups),('feasibility',cases),('verification',checks),('representatives',profiles)]:
        save(ROOT/(name+'.csv'),rows)
    print('Verified',sum(x['n'] for x in checks),'precincts',sum(x['k'] for x in checks),'final groups',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('tables',type=Path);main(a.parse_args().tables)
