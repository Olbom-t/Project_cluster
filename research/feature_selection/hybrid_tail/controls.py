from shared import HERE,load,old,evaluate_outer,setting,key,seed,data_draw,np,CACHE
def run():
    _,x,names,*_=load(7)
    with np.load(CACHE/'7/ensemble/native.npz') as arc:
        cfg=str(arc['alg']),int(arc['k'])
    for m in ['hyper','multi']:
        for j in range(4):
            path=HERE/'controls'/f'{m}_{j}.npz'
            if path.exists():continue
            raw=data_draw(x,names,seed(m,j),m)
            c,_=old.canonical(raw,names)
            grid,labels=evaluate_outer(c,cfg)
            ident=key(setting(grid)[0])
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,seed=seed(m,j),alg=ident[0],k=ident[1],y=labels[ident])
            print(m,j,ident,flush=True)
if __name__=='__main__':run()
