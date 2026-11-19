"""Show a real representative precinct and its complete distribution for every final group."""
from study import *


def main(tables):
    all_rows=[]
    for i,r in pd.read_csv(HERE.parent/'inventory.csv').iterrows():
        key=f'{i+1:02d}';out=HERE/'revision31'/'transfer'/key
        f,c,p,names=read_file(tables/r.source)
        labels=pd.read_csv(out/'labels.csv').final.to_numpy()
        groups=pd.read_csv(out/'groups.csv').query("profile=='final'").set_index('cluster')
        for cl,stat in groups.iterrows():
            idx=np.flatnonzero(labels==cl)
            matrix=squareform(tv(p[idx])) if len(idx)>1 else np.zeros((1,1))
            row=idx[np.argmin(matrix.sum(axis=1).round(12))]
            d=dict(id=key,region=r.region,election=r.election,cluster=cl,n=len(idx),
                   qualified=bool(len(idx)>1 and stat.F5>=.9-TOL),F5=stat.F5,J=stat.J_mean,
                   medoid=f.uik.iat[row],source_line=f.source_line.iat[row],valid=int(c[row].sum()),
                   votes=json.dumps(c[row].tolist()))
            d.update({f'share_{j+1}':v for j,v in enumerate(p[row])})
            all_rows.append(d)
    save(HERE/'revision31'/'representatives.csv',all_rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);main(ap.parse_args().tables)
