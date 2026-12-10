from evaluate import P,load,pd,np,replay
def run():
    a=pd.read_csv(P/'assignments.csv')
    profiles=pd.read_csv(P/'profiles.csv')
    refs={};tabs=[]
    for i,sub in a.groupby('id',sort=False):
        sub=sub.copy();tabs.append(sub)
        if i not in (5,7,19):continue
        keys,x,names,*_=load(i)
        np.testing.assert_array_equal(keys.source_line,sub.source_line)
        lines=profiles[profiles.id==i].drop_duplicates('group').sort_values('group').source_line
        ix=pd.Index(keys.source_line).get_indexer(lines)
        assert np.all(ix>=0)
        refs[i]=(ix,sub.group.to_numpy()-1,x[ix]/x[ix].sum(1,keepdims=True))
    out=pd.DataFrame(replay(refs,tabs))
    assert len(out)==24
    out.to_csv(P/'replays.csv',index=False)
    pd.concat(tabs).to_csv(P/'assignments.csv',index=False,na_rep='NA')
if __name__=='__main__':run()
