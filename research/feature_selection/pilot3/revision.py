"""Replay the sealed implementation, changing only the Monte Carlo budget, in a separate output tree."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import transfer

ROOT=Path(__file__).resolve().parent
NEW=ROOT/'revision31'


def prepare():
    NEW.mkdir(exist_ok=True)
    cfg=json.loads((ROOT/'protocol.json').read_text())
    cfg.update(version='3.1',repeats=80)
    path=NEW/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==cfg
        return
    original={f.parent.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((ROOT/'transfer').glob('*/summary.json'))}
    ext={f.parent.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((ROOT/'transfer').glob('*/precision.json'))}
    assert len(original)==12 and len(ext)==4
    path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    (NEW/'decision.json').write_text(json.dumps(dict(
        reason='Monte Carlo precision: three tentative reductions had indeterminate ARI differences at 20 draws. '
        'Extending every preselected reduction to 80 indicated three confirmations. '
        'Replay the entire comparison on all twelve with 80 paired draws and unchanged geometry, '
        'coverage, quality and ARI margins. All twelve are development data for this revision.',
        version30_receipts=original,exploratory_precision_receipts=ext,
        locked_code_hash=hashlib.sha256((ROOT/'transfer.py').read_bytes()).hexdigest(),
        config_hash=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('tables',type=Path);parser.add_argument('keys',nargs='*')
    args=parser.parse_args();prepare()
    # Keep the frozen v3.0 implementation byte-for-byte. Only its configuration/output root changes.
    transfer.HERE=NEW
    inventory=pd.read_csv(ROOT.parent/'inventory.csv')
    for key in args.keys:
        transfer.evaluate(inventory.iloc[int(key)-1].source,key,args.tables)
