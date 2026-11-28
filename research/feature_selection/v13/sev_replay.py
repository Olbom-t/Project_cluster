from study13 import *
from controls import old
def check():
    f,c,names=load(20);canon,order=old.canonical(c,names);s=old.spec(pd.read_csv(BASE/'EV1_receipt2/runs/A/20.csv').s.iloc[0]);rows=[]
    for m in ('hyper','multi'):
        for j in range(32):
            x=old.draw(canon,8121000+20000+100000*(m=='multi')+j,m)[:,np.argsort(order)]
            trial=old.Pipeline(x,names);ss=old.backmap(s,trial.order);q=trial.obs(ss)
            chosen=pd.read_csv(BASE/f'EV1_receipt2/runs/A/20_{m}_{j:02}.csv').iloc[0]
            rows.append(dict(model=m,rep=j,in_bank=ss in trial.pool,max_loss=q['maxloss'] if q['scope']=='all_pairs' else old.losses(x,s)['maxloss'],
                             rec=q['reconstruction'],certified=q['metric_ok'] and q['reconstruction']<=.02,
                             repeated=chosen.s==old.name(s),winner=chosen.s))
    save('sev','same_draw',rows)
if __name__=='__main__':check()
