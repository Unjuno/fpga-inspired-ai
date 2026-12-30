"""Eliminate low comparator bits by moving thresholds to representable boundaries."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage291'))
from center import Compact,quantize,T,run,MODES

POLICIES = ('zero','exact','floor2','floor3','floor4','floor5','near2','near3','near4','near5')


def thresholds(policy):
    with (ROOT.parent/'stage291/medians.csv').open() as f:
        values = T.tensor([int(r['threshold']) for r in csv.DictReader(f)])[::3]
    if policy=='zero':
        return T.zeros_like(values)
    if policy=='exact':
        return values
    step = 1<<(8-int(policy[-1]))
    offset = step//2 if policy.startswith('near') else 0
    return (((values+offset)//step)*step).clamp(-128,128-step)


class Slice(Compact):
    def __init__(self,policy,n):
        super().__init__('stride32',n)
        self.cut = CUTS[policy]

    def signature(self,seq,hidden):
        return (quantize(hidden)[:,self.channels]>=self.cut).int()


if __name__=='__main__':
    if len(sys.argv)>1:
        CUTS = {p:thresholds(p) for p in POLICIES}
        run(int(sys.argv[1]),ROOT,POLICIES,Slice)
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==643*len(MODES)*len(POLICIES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
