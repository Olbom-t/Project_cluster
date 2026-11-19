"""Seal the comparison rules after development and before validation."""
from study import *


def main():
    root=HERE/'transfer'
    config=json.loads((HERE/'protocol.json').read_text())
    seal=root/'freeze.json'
    inputs=[HERE/f for f in ['protocol.json','study.py','transfer.py','../pilot2/adaptive.py','../pilot2/stability.py','../pilot1/core.py']]
    hashes={str(f.relative_to(HERE)):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    if seal.exists():
        assert json.loads(seal.read_text())['inputs']==hashes,'Version the changed protocol'
        return
    assert not any((root/i/'summary.json').exists() for i in config['transfer_files'])
    evidence={}
    for key in DEV:
        r=HERE/'results'/key
        obj=pd.read_csv(r/'objectives_by_size.csv')
        intensity=pd.read_csv(r/'intensity.csv')
        assert intensity.query("scope=='all'").groupby('fraction').rep.nunique().eq(24).all()
        assert intensity.fraction.nunique()==4 and set(obj.rule)=={'A','B','C'}
        for f in ['objectives_by_size.csv','intensity.csv','thresholds.csv','previous_gates.csv','linkages.csv','single_effects.csv']:
            evidence[key+'/'+f]=hashlib.sha256((r/f).read_bytes()).hexdigest()
    for key in config['development_files']:
        assert (root/key/'summary.json').exists()
    seal.write_text(json.dumps(dict(inputs=hashes,development_evidence=evidence,
        tested_later=config['transfer_files'],decision='Full reference vs single constrained procedure. '
        'An absolute-similarity coverage claim is independent of mask selection. No outcome-driven tuning on ten files.'),
        ensure_ascii=False,indent=2))


if __name__=='__main__':main()
