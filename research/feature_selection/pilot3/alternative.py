"""Development-only direct feature filter based on between-group variance (eta squared)."""
from study import *


def build(p):
    g=graph(p);n,d=p.shape
    ref=adaptive(tree_view(g.dist,g),g)
    centered=p-p.mean(axis=0);den=(centered**2).sum(0)
    between=np.zeros(d)
    for j in np.unique(ref):
        block=centered[ref==j]
        between+=len(block)*block.mean(axis=0)**2
    eta=np.divide(between,den,out=np.zeros(d),where=den>0)
    order=np.lexsort((np.arange(d),-eta))
    rows={};labels={}
    for m in range(1,d+1):
        s=tuple(sorted(order[:m]))
        dist=tv(p[:,s]) if m<d else g.dist
        y=adaptive(tree_view(dist,g),g) if m<d else ref
        qa,_=quality(y,g)
        rows[m]=dict(m=m,mask=mask(s),selected=codes(s),agreement_to_full=adjusted_rand_score(ref,y),**qa)
        labels[m]=y
    return g,rows,labels,eta


def main(tables):
    for key,file in DEV.items():
        _,c,p,_=read_file(tables/file);d=p.shape[1]
        g,rows,labels,eta=build(p)
        repeats=[]
        for r in range(12):
            q=draw(c,.95,r);_,seq,trial,_=build(q)
            for m in rows:
                repeats.append(dict(m=m,rep=r,same=rows[m]['mask']==seq[m]['mask'],
                      ari=adjusted_rand_score(labels[m],trial[m]),trial_coverage=seq[m]['coverage']))
        reps=pd.DataFrame(repeats)
        for m,original in rows.items():
            s=parts(original['mask'],d);z=metrics(g,tv(p[:,s]))
            srep=reps[reps.m==m]
            original.update(**z,same=srep.same.mean(),ari=srep.ari.mean(),ari_q10=srep.ari.quantile(.1),
                            ari_q90=srep.ari.quantile(.9))
        save(HERE/'results'/key/'alternative_eta.csv',list(rows.values()))
        save(HERE/'results'/key/'alternative_eta_repeats.csv',reps)
        save(HERE/'results'/key/'alternative_eta_scores.csv',[dict(component=j+1,eta2=v) for j,v in enumerate(eta)])
        print(key,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',type=Path);main(ap.parse_args().tables)
