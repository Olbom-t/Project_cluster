"""Freeze the mask bank using only the archived CM evaluations."""
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
AREA=HERE.parent
IDS=(3,5,7,14,17)

def freeze():
    rows=[]
    for i in IDS:
        prior=pd.read_csv(AREA/"cm1_sufficient/results"/str(i)/"native_masks.csv")
        archived=pd.read_csv(AREA/"cm1_search/results/native_fits.csv").query("id==@i")
        near=pd.read_csv(AREA/"cm1_near/results/fits.csv").query("id==@i")
        sample=pd.read_csv(AREA/"cm1_mixed/results"/str(i)/"sample.csv")
        facts=pd.concat([prior,archived,near,sample],ignore_index=True)
        facts=facts.dropna(subset=["alg"]).drop_duplicates("mask").set_index("mask")
        individual=facts[facts.failures.eq("individual")]
        gain=individual[individual.qpath.eq(True)|individual.cpath.eq(True)]
        boundary=individual.sort_values(["q","mask"]).index[0]
        for s,r in facts.iterrows():
            methods=[]
            if s in gain.index:methods.append("archived_gain")
            if s==boundary:methods.append("boundary")
            old=prior[prior["mask"].eq(s)]
            if len(old):
                methods.extend(m for m in str(old.iloc[0].methods).split("|") if m in ("CM1.2-D","mass","variance"))
            if methods:
                rows.append(dict(id=i,mask=s,methods="|".join(methods),alg=r.alg,k=int(r.k),dim=int(r.dim),
                                 previous_failures=r.failures,archived_q=r.q,previous_accepted=bool(r.accepted)))
    bank=pd.DataFrame(rows).sort_values(["id","mask"])
    bank.to_csv(HERE/"bank.csv",index=False)

if __name__=="__main__":freeze()
