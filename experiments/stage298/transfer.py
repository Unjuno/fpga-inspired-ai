"""Replay frozen thresholds on a third repository snapshot."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage295'))
import cluster
from guard import corpus

POLICIES = ('zero','exact','near2','floor4','native8','within8','sorted8','sorted4','sorted2','sorted1')


if __name__=='__main__':
    names,rows = corpus(ROOT)
    if len(sys.argv)>1:
        cluster.MAPS = {p:cluster.layout(p) if p in cluster.POLICIES else
                        (cluster.T.arange(32),cluster.thresholds(p)) for p in POLICIES}
        cluster.run(int(sys.argv[1]),ROOT,POLICIES,cluster.Cluster,lambda:(names,rows))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==len(rows)*len(cluster.MODES)*len(POLICIES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
