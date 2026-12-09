import json
from archived import HERE,np,pd,archive,load,old,quality,chance,details,data_draw,outer_seed,margins,compact_geometry
from residual import fit

def run(i,m,j,ref=None):
    keys,x,names,*_=load(i)
    dest=HERE/str(i);dest.mkdir(exist_ok=True)
    seed=0 if m=='native' else outer_seed(i,m,j)
    raw=x if m=='native' else data_draw(x,names,seed,m)
    F=old.exact_matrix(raw,old.atom(raw.shape[1]))
    y,nodes=fit(raw,F);k=len(np.unique(y))
    if k==1:
        q=dict(**compact_geometry(F,y),sil=np.nan,unjustified=np.nan,median_margin=np.nan)
    else:
        margin=margins(F,y)
        q=dict(**quality(F,y),median_margin=np.median(margin[np.isfinite(margin)]))
    J=None
    if ref is not None:
        ar,J,_=chance(ref,y,114500+j)
        q.update(ari=ar,J=J.mean(),weak=(J<.5).mean())
    else:
        (dest/'tree.json').write_text(json.dumps(nodes,indent=1))
        proportions=raw/raw.sum(1,keepdims=True)
        profiles=pd.DataFrame(proportions,columns=names).groupby(y+1).mean().rename_axis('group')
        profiles.insert(0,'n',np.bincount(y))
        profiles.to_csv(dest/'profiles.csv')
        groups=[]
        for g in np.unique(y):
            ix=np.flatnonzero(y==g)
            a,b=np.triu_indices(len(ix),1)
            groups.append(dict(group=int(g)+1,n=len(ix),q95=np.quantile(F[ix[a],ix[b]],.95)))
        pd.DataFrame(groups).to_csv(dest/'group_quality.csv',index=False)
        keys[['source_line','uik']].assign(group=y+1).to_csv(dest/'assignments.csv',index=False)
    print(i,m,j,k,flush=True)
    return dict(id=i,model=m,rep=j,seed=seed,arm='new',k=k,**q),y,J

def main():
    rows=[];refs={};screen=[]
    for i in [5,7,19]:
        prev=pd.read_csv(archive(i)/'comparison.csv')
        rows.extend(prev.assign(id=i).to_dict('records'))
        base=prev.query("arm=='core' and model=='native'").iloc[0]
        row,y,_=run(i,'native',-1)
        rows.append(row);refs[i]=y
        good=row['k']>1 and row['sil']>0 and (row['q']<=base.q-.01 or
            (row['worst']<=base.worst-.01 if i!=19 else row['c10']>=.90))
        screen.append(dict(id=i,passed=bool(good)))
    (HERE/'screen.json').write_text(json.dumps(screen,indent=1))
    if any(v['passed'] for v in screen):
        for i in refs:
            a=pd.read_csv(HERE/str(i)/'assignments.csv')
            for m in ['hyper','multi']:
                peers=[]
                for j in range(4,8):
                    row,_,J=run(i,m,j,refs[i]);rows.append(row);peers.append(J)
                a['J_'+m]=np.mean(peers,axis=0)
            a.to_csv(HERE/str(i)/'assignments.csv',index=False)
    pd.DataFrame(rows).to_csv(HERE/'comparison.csv',index=False,na_rep='NA')
if __name__=='__main__':main()
