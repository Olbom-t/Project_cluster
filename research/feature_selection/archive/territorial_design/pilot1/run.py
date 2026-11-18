"""Run the preconfigured pilot on the two audited working tables."""
import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from core import CFG, HERE, digest, metric_analysis, read_file, save_table, split_tik
from selection import inspect_subsets, search
from cluster import considered, stability


def run(tables,out,key):
    out.mkdir(parents=True,exist_ok=True)
    native = tables / CFG['datasets'][key]
    frame,counts,p,names=read_file(native)
    group=split_tik(frame)
    split=frame[['source_line','tik','uik']].copy()
    split['split']=group
    split.to_csv(out/'split.csv',encoding='utf-8-sig',index=False)
    fit=group=='fit'; probe=group=='probe'
    train=frame[fit].reset_index(drop=True)
    query=frame[probe].reset_index(drop=True)
    times={}
    start=perf_counter()
    metric_analysis(train,counts[fit],p[fit],names,out)
    times['metrics']=perf_counter()-start
    print(key,'metrics',flush=True)
    start=perf_counter()
    trained,best=search(p[fit],CFG['seed'],out,'fit')
    newsets,_=search(p[probe],CFG['seed'],out,'probe_refit')
    inspect_subsets(p[probe],query,trained,best,out)
    times['search_and_geometry']=perf_counter()-start
    print(key,'selection',flush=True)
    start=perf_counter()
    ref=considered(out,p[fit],p[probe],query,trained,newsets)
    times['cluster']=perf_counter()-start
    print(key,'clusters',flush=True)
    start=perf_counter()
    stability(out,p[fit],p[probe],train.tik.to_numpy(),trained,ref)
    times['stability']=perf_counter()-start
    info=dict(python=sys.version,platform=platform.platform(),versions={k:version(k) for k in
        ['numpy','scipy','pandas','scikit-learn','matplotlib']},table_sha256=digest(native),
        config_sha256=digest(HERE/'config.json'),timing_seconds=times,
        rows={k:int(np.sum(group==k)) for k in ('fit','probe','reserve')},
        tiks={k:int(frame.tik[group==k].nunique()) for k in ('fit','probe','reserve')})
    (out/'run.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    print(key,'done',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',required=True,type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    parser.add_argument('--dataset',choices=CFG['datasets'])
    args=parser.parse_args()
    for key in ([args.dataset] if args.dataset else CFG['datasets']):
        run(args.tables,args.out/key,key)
