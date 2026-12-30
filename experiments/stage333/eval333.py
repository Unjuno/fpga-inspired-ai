"""Evaluate every routed design on the next document snapshot."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage332'))
from route332 import frontier
from search306 import cluster,T,cuts,corpus,MODES

if __name__=='__main__':
    bank = frontier()
    cluster.MAPS = {p:(T.arange(32),cuts(int(r['mask']))) for p,r in bank.items()}
    if len(sys.argv)>1:
        cluster.run(int(sys.argv[1]),ROOT,bank,cluster.Cluster,lambda:corpus(ROOT.parent/'stage329'))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==123*len(MODES)*len(bank) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
