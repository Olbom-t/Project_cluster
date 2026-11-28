from study13 import *
from controls import old
from structure12 import chance
def peers():
    for i in range(1,21):
        f,c,names=load(i);tag=f'{i:02}';y=pd.read_csv(R/'prefix_labels'/f'{tag}.csv').label.to_numpy()-1
        rr=pd.read_csv(R/'prefix_outer'/f'{tag}.csv');groups=pd.DataFrame(dict(group=np.unique(y)+1));rows=[]
        for m in ['H','M']:
            ps=[];gs=[]
            for r in rr.query('model==@m').itertuples():
                x=shares(draw(c,1340000+10000*i+100*(m=='M')+r.rep,m));z=tree(project(x,decode(r.s)),[int(r.k)])[r.k]
                ar,p,g=chance(y,z,91000+r.rep);assert np.isclose(ar,r.ARI)
                ps.append(p);gs.append(g)
            f['J_'+m]=np.mean(ps,axis=0);groups['J_'+m]=np.mean(gs,axis=0)
            rows.append(dict(model=m,weak=(f['J_'+m]<.5).mean(),weak_groups=(groups['J_'+m]<.5).mean()))
        save('peers',tag,rows);save('individual',tag,f);save('group_J',tag,groups)
if __name__=='__main__':peers()
