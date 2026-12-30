"""Co-locate activation channels so one fixed threshold can serve each lane."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage293'))
from slices import Compact,quantize,T,run,MODES,thresholds

POLICIES = ('identity','ordered','native8','within8','sorted8','sorted4','sorted2','sorted1')


def layout(policy):
    target = thresholds('exact')
    order = T.arange(32)
    if policy=='within8':
        order = (target.view(4,8).argsort(dim=1,stable=True)+8*T.arange(4)[:,None]).flatten()
    elif policy.startswith('sorted') or policy=='ordered':
        order = target.argsort(stable=True).view(8,4).T.flatten()
    levels = target[order]
    if policy not in ('identity','ordered'):
        groups = int(policy[-1])
        rows = levels.view(4,groups,8//groups).float()
        levels = rows.mean((0,2),keepdim=True).round().int().expand_as(rows).reshape(-1)
    assert order.sort().values.tolist()==list(range(32))
    return order,levels


class Cluster(Compact):
    def __init__(self,policy,n):
        super().__init__('stride32',n)
        order,self.cut = MAPS[policy]
        self.channels = self.channels[order]

    def signature(self,seq,hidden):
        return (quantize(hidden)[:,self.channels]>=self.cut).int()


if __name__=='__main__':
    MAPS = {p:layout(p) for p in POLICIES}
    if len(sys.argv)>1:
        run(int(sys.argv[1]),ROOT,POLICIES,Cluster)
    else:
        with (ROOT/'layout.csv').open('w') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow(['policy','beat','lane','channel','cut'])
            for policy,(order,levels) in MAPS.items():
                for i,(channel,cut) in enumerate(zip(order.tolist(),levels.tolist())):
                    out.writerow([policy,i//8,i%8,3*channel,cut])
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==643*len(MODES)*len(POLICIES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
