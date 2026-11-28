from controls import tab,old,load,save
for i in range(1,21):
    _,c,names=load(i);_,order=old.canonical(c,names);df=tab(i,'B_screen');nom=set(tab(i,'B_candidates').s.astype(str))
    df['canonical']=[old.backmap(old.spec(s),order) for s in df.s];df['smaller_rank']=0;df['stable_rank']=0
    wins=set()
    for arm,chunk in df.groupby('arm'):
        for rank in ['smaller_rank','stable_rank']:
            order_idx=sorted(chunk.index,key=lambda j:(df.at[j,'viol'],df.at[j,'dim'] if rank=='smaller_rank' else -min(df.at[j,'H'],df.at[j,'M']),df.at[j,'loss'],df.at[j,'canonical']))
            for r,ix in enumerate(order_idx,1):df.loc[ix,rank]=r
            wins.add(df.at[order_idx[0],'s'])
    assert wins==nom
    df['outcome']=['проверен на полном файле' if s in nom else 'вне первых мест обоих правил и обоих режимов' for s in df.s]
    save('screen',f'{i:02}',df.drop(columns=['canonical']))
