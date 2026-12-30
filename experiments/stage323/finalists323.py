"""Freeze the first calibration maximum per method across all starts."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage307'))
from holdout307 import cluster,T,cuts,corpus,MODES,LEVELS as controls,calibration


def choose():
    with (ROOT.parent/'stage321/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    return {m:max((r for r in rows if r['method']==m),key=lambda r:int(r['total']))
            for m in ('shuffle','adjacent','similar','distant','hill')}


WINNERS = choose()
LEVELS = {m:cuts(int(r['mask'])) for m,r in WINNERS.items()}
LEVELS.update({m:controls[m] for m in ('lane','floor3','floor4','start')})
cluster.MAPS = {m:(T.arange(32),v) for m,v in LEVELS.items()}


if __name__=='__main__':
    if sys.argv[1:]==['check']:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cluster.run(116,Path(tmp),WINNERS,cluster.Cluster,calibration)
            with (Path(tmp)/'rows_116.csv').open() as f:
                records = list(csv.reader(f))
            for p,w in WINNERS.items():
                for m in MODES:
                    assert sum(int(r[8]) for r in records if r[1]==m and r[4]==p)==int(w[m])
    elif len(sys.argv)>1:
        cluster.run(int(sys.argv[1]),ROOT,LEVELS,cluster.Cluster,lambda:corpus(ROOT))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==118*len(MODES)*len(LEVELS) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
        with (ROOT/'chosen.csv').open('w') as f:
            out = csv.DictWriter(f,fieldnames=['method','seed','step','mask','total'],extrasaction='ignore',lineterminator='\n')
            out.writeheader()
            out.writerows(WINNERS.values())
