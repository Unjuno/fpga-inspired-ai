"""Allocate 96 nominal threshold bits by channel or physical lane."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage295'))
import cluster
from cluster import T,thresholds
from guard import corpus

POLICIES = [f'{kind}{rule}' for kind in ('near','floor')
            for rule in ('3','channel','lane','random','reverse')]


def plan(policy):
    kind = 'near' if policy.startswith('near') else 'floor'
    rule = policy[len(kind):]
    if rule=='3':
        return T.full((32,),3),thresholds(policy)
    low,high = thresholds(kind+'2'),thresholds(kind+'4')
    target = thresholds('exact')
    gain = (low-target).abs()-(high-target).abs()
    if rule=='lane':
        gain = gain.view(4,8).sum(0)
    elif rule=='random':
        gain = T.randperm(32,generator=T.Generator().manual_seed(301))
    elif rule=='reverse':
        gain = -gain
    rank = gain.argsort(descending=True,stable=True).argsort()
    select = (rank<len(rank)//2).repeat(32//len(rank))
    return 2+2*select.int(),T.where(select,high,low)


if __name__=='__main__':
    names,rows = corpus(ROOT.parent/'stage298')
    if len(sys.argv)>1:
        cluster.MAPS = {p:(T.arange(32),plan(p)[1]) for p in POLICIES}
        cluster.run(int(sys.argv[1]),ROOT,POLICIES,cluster.Cluster,lambda:(names,rows))
    else:
        with (ROOT/'layout.csv').open('w') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow(['policy','channel','width','cut'])
            for p in POLICIES:
                widths,cuts = plan(p)
                assert widths.sum()==96
                out.writerows((p,3*i,w,c) for i,(w,c) in enumerate(zip(widths.tolist(),cuts.tolist())))
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==len(rows)*len(cluster.MODES)*len(POLICIES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
