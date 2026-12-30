"""Transfer of best-so-far placements at fixed search budgets."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage306'))
from search306 import Trace,cluster,T,corpus,cuts,replay,MODES


def winners(source=ROOT.parent/'stage311'):
    with (source/'raw.csv').open() as f:
        best = {}
        for row in csv.DictReader(f):
            key = row['method'],row['seed']
            if key not in best or int(row['total'])>int(best[key]['total']):
                best[key] = row
            if int(row['step']) in (0,16,32,64,96):
                yield dict(best[key],budget=row['step'])


def main(root=ROOT,source=ROOT.parent/'stage311'):
    rows = list(winners(source))
    masks = np.array([int(r['mask']) for r in rows],dtype=np.uint32)
    names,tokens = corpus(ROOT.parent/'stage307')
    cluster.MAPS = {'start':(T.arange(32),cuts(int(masks[0])))}
    totals = np.zeros((len(rows),len(MODES)),dtype=np.int64)
    with tempfile.TemporaryDirectory() as tmp:
        for start in range(0,len(names),64):
            Trace.traces.clear()
            batch = slice(start,start+64)
            cluster.run(116,Path(tmp),['start'],Trace,lambda:(names[batch],tokens[batch]))
            results = np.stack([replay(t,masks) for t in Trace.traces])
            with (Path(tmp)/'rows_116.csv').open() as f:
                assert results[:,0].flatten().tolist()==[int(r[8]) for r in csv.reader(f)]
            totals += results.sum(2).T
    with (root/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['method','seed','budget','step','mask','calibration',*MODES,'total'])
        for r,t in zip(rows,totals):
            out.writerow([r['method'],r['seed'],r['budget'],r['step'],r['mask'],r['total'],*t,t.sum()])


if __name__=='__main__':
    main()
