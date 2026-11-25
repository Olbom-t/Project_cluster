"""Conditional Monte Carlo calibration from actual paired full-file perturbation effects."""
from distances import *
from scipy.stats import t
def donor(sc,i):
    c,y,b=development(sc,i)
    s=truth_state(c.shape[1],b);full=atom(c.shape[1])
    labels=[fit(exact_matrix(c,z),("medoids",3))[0] for z in (full,s)]
    rows=[]
    for h,m in enumerate(v.MODELS):
        for rep in range(96):
            a=stage_a.draw(c,80071201+10000*h+rep,m)
            vals=[]
            for ss,z in zip((full,s),labels):
                zz=fit(exact_matrix(a,ss),("medoids",3))[0]
                ari,p,_=overlap(z,zz);vals.append(np.array([ari,np.nan_to_num(p).mean()]))
            rows.append(dict(h=h,rep=rep,ari=(vals[1]-vals[0])[0],peer=(vals[1]-vals[0])[1]))
    save("power_donors",dataset_key(sc,i),rows)
def experiment():
    rng=np.random.default_rng(628341);rows=[]
    for f in sorted((OUT/"power_donors").glob("*.csv")):
        d=pd.read_csv(f)
        samples=np.column_stack([d.loc[d.h==h,["ari","peer"]].to_numpy() for h in (0,1)])
        # H/M realizations independent; columns within model retain their pairing.
        samples-=samples.mean(0)
        for delta,means in [("boundary",[-.02,0,0,0]),("equal",[0.,0.,0.,0.]),("gain",[.02]*4),("harm",[-.05,0,0,0])]:
            n=600;M=4
            x=samples[rng.integers(96,size=(n,M,96))]+means
            for rule,den,seq,prefix in [("single12",1,False,False),("v10_T12",2*6*(M+15),False,False),("family12",M,False,False),("family96",M,False,False),("family_sequential",M,True,False),("ordered_sequence",1,True,True)]:
                verdict=np.zeros((n,M),int);used=np.zeros_like(verdict)
                looks=[12,32,96] if seq else [96 if rule=="family96" else 12]
                for R in looks:
                    a=x[:,:,:R];avg=a.mean(2);se=a.std(2,ddof=1)/np.sqrt(R)
                    lo=avg-t.ppf(1-.025/(den*len(looks)),R-1)*se
                    hi=avg+t.ppf(1-.025/(4*den*len(looks)),R-1)*se
                    active=verdict==0;used[active]=R
                    verdict[active&(lo.min(-1)>-.02)]=1
                    verdict[active&(hi.min(-1)<-.02)]=-1
                passed=verdict==1
                if prefix:passed=np.logical_and.accumulate(passed,axis=1)
                rows.append(dict(donor=f.stem,law=delta,rule=rule,simulations=n,candidates=M,p_NI=passed.mean(),p_any=passed.any(1).mean(),p_harm=(verdict==-1).mean(),mean_R=used.mean()))
    save("power","simulation",rows)
if __name__=="__main__":
    for sc in (1,2,3):
        for i in range(3):donor(sc,i)
    experiment()
