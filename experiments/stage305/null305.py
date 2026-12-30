"""Additional random allocations for the surprising Stage 301 floor result."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage301'))
from allocation301 import T,cluster,thresholds,corpus

POLICIES = [f'random{i}' for i in range(302,314)]


def plan(policy):
    rng = T.Generator().manual_seed(int(policy[6:]))
    select = T.randperm(32,generator=rng)>=16
    return T.where(select,thresholds('floor4'),thresholds('floor2'))


if __name__=='__main__':
    names,rows = corpus(ROOT.parent/'stage298')
    if len(sys.argv)>1:
        cluster.MAPS = {p:(T.arange(32),plan(p)) for p in POLICIES}
        cluster.run(int(sys.argv[1]),ROOT,POLICIES,cluster.Cluster,lambda:(names,rows))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==len(rows)*len(cluster.MODES)*len(POLICIES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
