from prefix13 import *
from itertools import combinations
from scipy.stats import spearmanr
for sc in range(5):
    for j in range(12):
        c,theta,z=sample(sc,j);p=shares(c);N=c.sum(1)
        fit,screen,test=np.array_split(np.random.default_rng(1450741).permutation(len(c)),3)
        mu=p[fit].mean(0);rows=[]
        for g in combinations(range(c.shape[1]),2):
            w=weights(mu,g);v=theta[test][:,g];s=v.sum(1);recon=s[:,None]*w
            truth=np.mean(((recon-v)**2).sum(1)+((w@w)*s*(1-s)-(v*(1-v)).sum(1))/N[test])
            a=p[screen][:,g];pred=a.sum(1)[:,None]*w
            sq=((a-pred)**2).sum();total=((a-a.mean(0))**2).sum()
            rows.append(dict(sc=sc,rep=j,pair=code((g,)),target=truth,risk=lossrows(p[screen],N[screen],g,w).mean(),
                             variance=a.var(0).sum(),noise=np.mean((a*(1-a)).sum(1)/(N[screen]-1)),
                             unexplained=sq/total if total>0 else np.nan))
        save('forecast',f'S{sc}_{j:02}',rows)
