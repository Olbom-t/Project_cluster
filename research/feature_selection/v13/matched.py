from prefix13 import *
from engine import project,tree,choose
def matched():
    for tagfile in sorted((ROOT/'results/prefix_result').glob('*.csv')):
        tag=tagfile.stem;r=pd.read_csv(tagfile).iloc[0];s=decode(r.s)
        if tag.startswith('S'):
            sc,j=map(int,tag[1:].split('_'));c,ptrue,z=sample(sc,j)
        else:_,c,_=load(int(tag));z=ptrue=None
        p=shares(c);rows=[]
        for meth in ('mean','variance'):
            bs=baseline(p,s,meth);lab=tree(project(p,bs));k=choose(p,lab);y=lab[k]
            g,_=geometric(p,y)
            rows.append(dict(method=meth,dim=len(bs)-1,s=code(bs),k=k,truth_ARI=ari(z,y) if z is not None else np.nan,**g))
        save('matched',tag,rows)
if __name__=='__main__':matched()
