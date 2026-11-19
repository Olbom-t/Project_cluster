"""Report absolute and relative resolutions for all arrays, without changing the frozen choice."""
from math import sqrt
from study import *


def main(tables):
    rows=[]
    for i,entry in pd.read_csv(HERE.parent/'inventory.csv').iterrows():
        _,_,p,_=read_file(tables/entry.source);ref=graph(p);n=ref.n
        full=tree_view(ref.dist,ref)
        t10=np.quantile(ref.radii,.5,method='inverted_cdf')
        for kind,tau in [('abs2',.02),('abs3',.03),('abs5',.05),('abs7',.07),('abs10',.10),('median10',t10)]:
            deg=attach_edges(full,ref,tau)
            c,u,partition=prune(full,100,0,.9,ref);edges=deg.sum()/2;active=(deg>0).sum()
            for cap in (10,30,100):
                k=min(range(1,cap+1),key=lambda j:(-c[j],-round(u[j],12),j))
                y=partition(k);s,_=quality(y,ref);rel,_=quality(y,ref,tau)
                bound=min(n,np.floor(active/sqrt(.9)+TOL),np.floor((cap+sqrt(cap**2+8*cap*edges/.9))/2+TOL))
                rows.append(dict(id=f'{i+1:02d}',region=entry.region,election=entry.election,kind=kind,
                        tau=tau,cap=cap,k=k,edges=int(edges),isolated=n-active,possible_bound=bound/n,
                        coverage_relative=rel['coverage'],coverage_5=s['coverage'],relative_F=rel['F'],absolute_F=s['F']))
        save(HERE/'scales.csv',rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);main(ap.parse_args().tables)
