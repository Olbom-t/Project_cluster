import argparse
from math import comb
import hashlib
from zipfile import ZipFile
from itertools import combinations
from shared import *
from trees import PairGraph,Cuts
from adaptive import prune


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tables',type=Path,required=True);args=ap.parse_args()
    receipts={}
    study = PILOT.resolve().parent
    manifest = pd.read_csv(study / 'inventory.csv').set_index('source')
    for key,file in FILES.items():
        out=HERE/'results'/key
        f,_,p,names=read_file(args.tables/file);n,d=p.shape
        graph=PairGraph(p);full=2**d-1
        geo=pd.read_csv(out/'geometry.csv');screen=json.loads((out/'screen.json').read_text())
        cert=pd.read_csv(out/'exact_mean_all_masks.csv').set_index('mask')
        assert screen['envelope_masks']+screen['discarded']==len(cert)==2**d-d-2
        guarantee=pd.read_csv(out/'guarantee.csv')
        assert (guarantee.false_certified==0).all()
        for _,g in geo[geo['repr']=='pool'].iterrows():
            s=parts(int(g['mask']),d)
            reduced=distances(aggregate(p,s),'TV')
            loss=graph.dist-reduced
            assert np.min(loss)>-1e-11
            assert np.isclose(loss.mean(),g['mean'],atol=1e-12)
            if len(s)<d:
                assert np.isclose(loss.mean(),cert.loc[int(g['mask']),'mean'],atol=1e-12)
            assert int(np.sum((reduced<=.05+TOL)&(graph.dist>.05+TOL)))==g.false_5
        if d==4:
            for m in (1,2):
                for s in combinations(range(d),m):
                    loss=graph.dist-distances(aggregate(p,s),'TV')
                    assert np.isclose(cert.loc[mask(s),'mean'],loss.mean(),atol=1e-12)
        assign=pd.read_csv(out/'assignments.csv.gz')
        assert assign.uik.tolist()==f.uik.tolist() and assign.source_line.tolist()==f.source_line.tolist()
        parts_df=pd.read_csv(out/'partitions.csv');clusters=pd.read_csv(out/'cluster_quality_and_stability.csv.gz')
        for (k,rep,mode),group in clusters.groupby(['mask','representation','mode']):
            y=assign[f'{k}.{rep}.{mode}'].to_numpy()
            assert np.array_equal(np.bincount(y),group.sort_values('cluster').n.to_numpy())
            assert np.array_equal(group.pairs.to_numpy(),group.n.to_numpy()*(group.n.to_numpy()-1)//2)
            assert group.loc[group.n==1,'F5'].isna().all()
            assert group.mean_best_J.between(0,1).all()
        close=graph.dense<=.05+TOL
        np.fill_diagonal(close,False)
        deg=close.sum(1)
        decision=json.loads((out/'decision.json').read_text())
        for _,r in parts_df[(parts_df['mask'].isin([full,decision['initial']]))&(parts_df.representation=='pool')].iterrows():
            labels=assign[f"{r['mask']}.pool.{r['mode']}"].to_numpy()
            cov=u=0
            for c in set(labels):
                idx=np.flatnonzero(labels==c)
                if len(idx)<2: continue
                nb=close[np.ix_(idx,idx)].sum(1)
                if nb.sum()/(len(idx)*(len(idx)-1))>=.9-TOL:
                    cov+=len(idx);u+=np.divide(nb,deg[idx],out=np.zeros(len(idx)),where=deg[idx]>0).sum()
            assert np.allclose([cov/n,u/n],[r.coverage,r.utility],atol=1e-10)
        sen=pd.read_csv(out/'sensitivity.csv')
        assert len(sen)==len(parts_df)*20
        for _,grp in sen.groupby(['mask','representation','mode','tau']):
            assert np.all(np.diff(grp.sort_values('alpha').coverage)<=TOL)
        # Export usable complete-array labels for practical scenarios, including minimum k.
        k=decision['final'];cut=Cuts(graph,aggregate(p,parts(k,d)),primary_only=True)
        c,u,lab=prune(cut,100,2,.9,graph)
        result=f[['source_line','uik']].copy()
        for target in (.8,.9):
            possible=np.flatnonzero(c[1:]/n>=target-TOL)+1
            if possible.size:result[f'min_k_coverage_{round(target*100)}']=lab(int(possible[0]))
        for cap in CFG['operational_caps']:
            opt=min(range(1,cap+1),key=lambda j:(-c[j],-round(u[j],12),j))
            result[f'max_coverage_cap_{cap}']=lab(opt)
        detail = pd.read_csv(out/'adaptive_detailed_clusters.csv')
        detail = detail[detail['mask']==k]
        for scenario, groups in detail.groupby('scenario'):
            column = (scenario.replace('target','min_k_coverage_') if scenario.startswith('target')
                      else scenario.replace('cap_', 'max_coverage_cap_'))
            y = result[column].to_numpy()
            assert np.array_equal(np.bincount(y), groups.sort_values('cluster').n.to_numpy())
            for row in groups.itertuples():
                if row.n>1:
                    take = np.flatnonzero(y==row.cluster)
                    pairs = graph.dense[np.ix_(take,take)][np.triu_indices(row.n,1)]
                    assert np.isclose((pairs<=.05+TOL).mean(),row.F5,atol=1e-12)
        result.to_csv(out/'practical_assignments.csv',index=False,encoding='utf-8-sig')
        with ZipFile(study/'source_csv.zip') as archive:
            raw_hash = hashlib.sha256(archive.read(file)).hexdigest()
        assert raw_hash == manifest.loc[file, 'sha256']
        receipts[key]=dict(n=n,pairs=comb(n,2),envelope_reductions=screen['envelope_masks'],
                           checked_partitions=len(parts_df),clusters=len(clusters),sensitivity_rows=len(sen),
                           raw_file_sha256=raw_hash,working_table_sha256=digest(args.tables/file),config_sha256=digest(HERE/'config.json'))
    (HERE/'results'/'validation.json').write_text(json.dumps(receipts,indent=2,default=int))
    print(receipts)


if __name__=='__main__': main()
