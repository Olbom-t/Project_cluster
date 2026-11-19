"""Apply a requested coverage, group budget and optional stability threshold to a measured catalogue."""
import argparse,json,hashlib,tempfile
import pandas as pd
from diagnostics import ceiling
from method import *


def choose(file,result,out,target=.8,cap=None,min_j=0.,election=None,region=None):
    s=json.loads((result/'summary.json').read_text())
    receipt=json.loads((result/'input.json').read_text())
    if receipt['sha256']!=hashlib.sha256(file.read_bytes()).hexdigest():
        raise ValueError('Source checksum mismatch')
    if election:
        sys.path.insert(0,str(ROOT.parent))
        from audit import audit,write_rows
        _,_,records=audit(file,region,election)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'counts.csv';write_rows(path,records);f,c,p,names=read_file(path)
    else:f,c,p,names=read_file(file)
    labels=pd.read_csv(result/'assignments.csv')
    if list(f.uik)!=list(labels.uik) or list(f.source_line)!=list(labels.source_line):
        raise ValueError('Input rows do not match the catalogue')
    g=Array(p,s['tau'])
    y=labels.final.fillna(-1).to_numpy(int)
    if np.max(np.abs(np.array([g.stats(y)[0]['coverage']])-s['coverage']))>1e-9:raise ValueError('Coverage mismatch')
    gr=pd.read_csv(result/'groups.csv').query("profile=='final' and J_mean>=@min_j").sort_values(['n','cluster'],ascending=[False,True])
    if cap is not None:gr=gr.head(cap)
    want=int(np.ceil(g.n*target-TOL))
    prefix=np.searchsorted(gr.n.cumsum().to_numpy(),want,side='left')+1 if want else 0
    pick=gr.head(prefix);selected=labels.copy()
    selected['selected']=selected.final.where(selected.final.isin(pick.cluster)).astype('Int64')
    selected['status']=np.where(selected.selected.isna(),'не подтверждено','группа')
    ub,capub=ceiling(g.degree,g.true,s['m'],cap)
    ty=g.partition(s['mask'],'tree',s['m'])
    tree_count=int(np.sum(restrict(ty,s['m'],cap)>=0))
    out.mkdir(parents=True,exist_ok=True)
    chosen=int(pick.n.sum())
    info=dict(target=target,requested_k_max=cap,min_J=min_j,k=len(pick),covered=chosen,coverage=chosen/g.n,
              certified_upper_any=ub/g.n,certified_upper_cap=capub/g.n,exact_tree_capacity=tree_count/g.n,
              mathematically_impossible=want>ub,impossible_with_cap=want>capub,
              impossible_on_this_tree_even_without_J=want>tree_count,found=chosen>=want,
              general_status=('решение найдено' if chosen>=want else 'невозможно при любом k' if want>ub else
                 'невозможно при указанном лимите' if want>capub else 'решение не найдено, общей невозможности не доказано'))
    (out/'feasibility.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    selected[['source_line','uik','selected','status']].to_csv(out/'assignments.csv',index=False)
    return info


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('file',type=Path);a.add_argument('result',type=Path)
    a.add_argument('out',type=Path);a.add_argument('--target',type=float,default=.8);a.add_argument('--max-groups',type=int)
    a.add_argument('--min-j',type=float,default=0.);a.add_argument('--raw-election',choices=['дума','президент']);a.add_argument('--region');args=a.parse_args()
    if args.raw_election and not args.region:a.error('--region required for raw file')
    if not 0<=args.target<=1 or not 0<=args.min_j<=1 or (args.max_groups is not None and args.max_groups<1):
        a.error('Invalid target, group limit or Jaccard threshold')
    choose(args.file,args.result,args.out,args.target,args.max_groups,args.min_j,args.raw_election,args.region)
