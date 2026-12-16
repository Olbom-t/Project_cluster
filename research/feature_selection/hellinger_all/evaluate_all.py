"""Descriptive comparisons, not a new selection rule."""
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
R=P/'results'
def eps(x):return min(.01,.1*max(x,.05))
def form(a,b):
    if a.k<2 or b.k<2:return False
    return (all(a[c]-b[c]<=eps(b[c])+1e-12 for c in ('q','worst','bigq'))
            and b.sil-a.sil<=.02+1e-12 and b.c10-a.c10<=.02+1e-12 and a.unjustified-b.unjustified<=.02+1e-12)
def gains(a,b):
    return {c for c in ('q','worst','c10') if ((a[c]-b[c]>=.05-1e-12) if c=='c10' else (b[c]-a[c]>=.01-1e-12))}
def compare(df,rep):
    out=[]
    by=rep.groupby(['id','v','model']).mean(numeric_only=True)
    for (i,v),a in df.set_index(['id','v']).iterrows():
        if v not in (2,4,5):continue
        ref=1 if v==2 else 3
        b=df.query('id==@i and v==@ref').iloc[0]
        pair=rep.query('id==@i and v==@v')
        base=rep.query('id==@i and v==@ref')
        assert len(pair)==8
        red=a.r<a.r0
        comparable=(a.k>=2 and b.k>=2)
        valid=pair.k.between(2,80).all() and base.k.between(2,80).all()
        shape=form(a,b)
        gain=gains(a,b)
        again=gain.copy()
        more=True
        for model in ['H','M']:
            A=by.loc[i,v,model];B=by.loc[i,ref,model]
            more &= form(A,B)
            again &= gains(A,B)
        stab=all(a[c]>=b[c]-.02-1e-12 for c in ('ariH','ariM','JH','JM'))
        abs_ari=a.ariH>=.8 and a.ariM>=.65
        short=(pair['dim']<a.r0).all()
        allpass=bool(comparable and red and short and shape and more and again and stab and abs_ari and a.P1==1)
        result=dict(id=i,region=a.region,type=a.type,v=v,mode=a['mode'],red=int(red),comparable=int(comparable),
                    valid=int(valid),short8=int(short),signal=','.join(sorted(gain)) or '—',repeat_signal=','.join(sorted(again)) or '—',
                    shape=int(shape),shape_hm=int(more),NI=int(stab),threshold=int(abs_ari),P1=a.P1,success=int(allpass))
        for c in ['q','worst','c10','sil','unjustified','margin','k','ariH','ariM','JH','JM','reliable']:
            result['d_'+c]=a[c]-b[c]
        if not comparable:
            verdict='Нет двух групп у базы' if a.k>=2 else 'Нет разделения'
        elif not red:verdict='Полный состав'
        elif allpass:verdict='Комплексное улучшение'
        elif shape and stab and a.P1==1 and more and short:verdict='Частичное преимущество'
        elif any([a.q<b.q-1e-12,a.worst<b.worst-1e-12,a.c10>b.c10+1e-12,a.sil>b.sil+1e-12,a.unjustified<b.unjustified-1e-12,
                  a.ariH>b.ariH+1e-12 and a.ariM>b.ariM+1e-12]):verdict='Компромисс'
        else:verdict='Ухудшение'
        result['verdict']=verdict
        if not comparable:
            for c in ['signal','repeat_signal','shape','shape_hm','NI']:result[c]=np.nan
        out.append(result)
    return pd.DataFrame(out)
def aggregate(df):
    fields='n r0 r shrink k minimum maximum single q worst bigq c10 c15 c20 sil margin unjustified ariH ariM JH JM reliable harm harm_share hard peak concentration isolates P1 sameH sameM same_kH same_kM dimH dimM kH kM oneH oneM'.split()
    low=set('shrink c10 c15 c20 sil margin ariH ariM JH JM reliable P1 sameH sameM same_kH same_kM'.split())
    rows=[]
    for (typ,v,mode),g in df.groupby(['type','v','mode']):
        for c in fields:
            z=g[c].dropna()
            idx=z.idxmin() if c in low else z.idxmax()
            rows.append(dict(type=typ,v=v,mode=mode,metric=c,N=len(z),avg=z.mean(),median=z.median(),
                low=z.min(),high=z.max(),worstvalue=z.loc[idx] if c not in ['n','r0','r','k','minimum','maximum','kH','kM','dimH','dimM'] else np.nan,
                worstid=','.join(map(str,g.loc[g[c]==z.loc[idx],'id'])) if c not in ['n','r0','r','k','minimum','maximum','kH','kM','dimH','dimM'] else '—'))
    return pd.DataFrame(rows)
def frequencies(d):
    rows=[]
    for (t,v),g in d.groupby(['type','v']):
        h=g[(g.red==1)&(g.comparable==1)]
        rows.append(dict(type=t,v=v,mode=g['mode'].iloc[0],N=len(g),reduced=g.red.sum(),tested=len(h),success=g.success.sum(),
             less_q=(h.d_q< -1e-12).sum(),less_w=(h.d_worst< -1e-12).sum(),both=((h.d_q< -1e-12)&(h.d_worst< -1e-12)).sum(),
             higher_sil=(h.d_sil>1e-12).sum(),less_k=(h.d_k<0).sum(),less_U=(h.d_unjustified< -1e-12).sum(),
             NI=h.NI.sum(),nonnegative=(h[['d_ariH','d_ariM','d_JH','d_JM']]>=-1e-12).all(axis=1).sum(),P1=h.P1.sum(),
             shape=h['shape'].sum(),signal=(h.signal!='—').sum(),repeat_signal=(h.repeat_signal!='—').sum(),reduced8=h.short8.sum()))
    return pd.DataFrame(rows)
def main():
    df=pd.read_csv(R/'summary.csv');rep=pd.read_csv(R/'trials.csv')
    assert len(df)==120 and len(rep)==960 and df.n.sum()==42436*5
    assert (rep.groupby(['id','model','rep']).seed.nunique()==1).all() and rep.seed.nunique()==192
    assert (df.query('v==4').k.values==df.query('v==5').k.values).all()
    for c in ['ariH','ariM','JH','JM']:assert (df[c].isna()==(df.k==1)).all()
    comp=compare(df,rep)
    freq=frequencies(comp)
    for name,obj in [('contrasts',comp),('frequencies',freq),('aggregates',aggregate(df))]:obj.to_csv(R/(name+'.csv'),index=False)
    print(freq.to_string(index=False))
    print(comp.query('v==4 or v==5').groupby(['v','verdict']).id.apply(list))
if __name__=='__main__':main()
