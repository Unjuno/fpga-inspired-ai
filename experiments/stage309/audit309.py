"""Post-selection audit of the complete search bank on held-out text."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage306'))
from search306 import Trace,cluster,T,corpus,cuts,replay,MODES


def main():
    with (ROOT.parent/'stage306/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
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
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['id','group','mask',*MODES,'total'])
        for r,t in zip(rows,totals):
            out.writerow([r['id'],r['group'],r['mask'],*t,t.sum()])


if __name__=='__main__':
    main()
