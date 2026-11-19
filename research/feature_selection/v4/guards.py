"""Check the sensitivity of each called guard to the independent 80 fixed-mask comparisons."""
import json
from method import *
import pandas as pd


def main():
    rows=[]
    for sfile in sorted((ROOT/'results').glob('*/summary.json')):
        s=json.loads(sfile.read_text())
        if not s['gate']:continue
        z=pd.read_csv(sfile.parent/'repeats.csv')
        a=z[z.profile=='first'].set_index('rep');b=z[z.profile=='full'].set_index('rep')
        fields=['ari','coverage','F_perturbed','worst_perturbed','good_coverage_original','F_original','worst_original']
        for j,field in enumerate(fields):
            excess=.02 if j==0 else np.minimum(.01,.05*b[field].to_numpy())
            delta=(a[field]-b[field]).to_numpy()
            rows.append(dict(id=sfile.parent.name,mask=s['first'],metric=field,mean_difference=delta.mean(),
                        lower_margin16=s['gate'][str(s['first'])][j],lower_margin80=paired_lower(delta+excess)))
    save(ROOT/'guard_comparison.csv',rows)


if __name__=='__main__':main()
