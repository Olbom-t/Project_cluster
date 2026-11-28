from prefix13 import sample
from study13 import *
for sc in range(5):
    for j in range(12):
        c,theta,z=sample(sc,j);a,y,*_=run(c);geom,_=geometric(shares(c),y)
        save('last_same',f'S{sc}_{j:02}',[dict(s=a['selected'],dim=a['dim'],k=a['k'],truth_ARI=ari(z,y) if z is not None else np.nan,**geom)])
