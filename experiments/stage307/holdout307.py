"""Freeze winners before running on a separate set of documents."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage306'))
from search306 import cluster,T,cuts,thresholds,corpus,MODES,plan,calibration


def choose():
    with (ROOT.parent/'stage306/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    winners = {}
    for g in ('start','swap','lane','random'):
        winners[g] = max((r for r in rows if r['group']==g),key=lambda r:int(r['total']))
    for m in MODES:
        winners[m] = max(rows,key=lambda r:int(r[m]))
    return winners


WINNERS = choose()
LEVELS = {p:cuts(int(r['mask'])) for p,r in WINNERS.items()}
LEVELS.update(floor3=thresholds('floor3'),floor4=thresholds('floor4'),blind=plan('floorrandom')[1])
cluster.MAPS = {p:(T.arange(32),v) for p,v in LEVELS.items()}


if __name__=='__main__':
    if sys.argv[1:]==['check']:
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        folder = Path(tmp.name)
        cluster.run(116,folder,WINNERS,cluster.Cluster,calibration)
        with (folder/'rows_116.csv').open() as f:
            records = list(csv.reader(f))
        for p,w in WINNERS.items():
            for m in MODES:
                assert sum(int(r[8]) for r in records if r[1]==m and r[4]==p)==int(w[m])
        tmp.cleanup()
    elif len(sys.argv)>1:
        cluster.run(int(sys.argv[1]),ROOT,LEVELS,cluster.Cluster,lambda:corpus(ROOT))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==321*len(MODES)*len(LEVELS) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
        with (ROOT/'chosen.csv').open('w') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow(['policy','id','mask'])
            out.writerows((p,w['id'],w['mask']) for p,w in WINNERS.items())
