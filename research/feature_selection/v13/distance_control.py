from controls import *
def check(i):
    _,c,n=load(i);c,_=old.canonical(c,n)
    ref=tab(i,'decisions').iloc[0];k=int(ref.k);bits=old.atom(c.shape[1]);rows=[];banks={}
    def configs(x):
        a=old.exact_matrix(x,bits);b=squareform(pdist(np.sqrt(shares(x)),'euclidean'))/np.sqrt(2)
        return {(metric,method):old.fit(mat,(method,k))[0] for metric,mat in [('TV',a),('Hellinger',b)] for method in ('medoids','hierarchy')}
    orig=configs(c)
    for m in ('hyper','multi'):
        for j in range(12):
            x=old.draw(c,8871200+1000*i+100000*(m=='multi')+j,m)
            for (metric,alg),y in configs(x).items():
                rows.append(dict(alg=alg,k=k,metric=metric,model=m,rep=j,ARI=ari(orig[metric,alg],y)))
    df=pd.DataFrame(rows)
    rr=tab(i,'fixed_grid').query('k==@k')
    for r in rr.itertuples():
        a=df[(df.alg==r.alg)&(df['metric']=='TV')&(df.model==r.model)].ARI.mean()
        assert abs(a-r.ari)<1e-10
    save('distance_factor',f'{i:02}',df)
for i in (14,16,19):check(i)
