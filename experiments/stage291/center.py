"""Compare raw signs with byte threshold bits and median-centered codes."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage287'))
from subsample import T,Compact,run,MODES
from anchors import trial,both

POLICIES = [f'{base}_{kind}' for base in ('random16','stride16','stride32','stride96')
            for kind in ('sign','zero','median')]


def quantize(x):
    return (x/(x.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127)).round().int()


@T.no_grad()
def fit():
    model = trial.make('A',34101,'eager').eval()
    codes = []
    for x in both()[1][:319,:63].split(32):
        h = model.emb(x)
        for block in model.blocks:
            h = block(h)
        codes.append(quantize(model.norm(h)).reshape(-1,96))
    return T.cat(codes).median(0).values


class Centered(Compact):
    def __init__(self,policy,n):
        base,self.kind = policy.split('_')
        super().__init__(base,n)

    def signature(self,seq,hidden):
        if self.kind=='sign':
            return super().signature(seq,hidden)
        threshold = MEDIANS if self.kind=='median' else 0
        return (quantize(hidden)>=threshold)[:,self.channels].int()


if __name__=='__main__':
    if sys.argv[1:]==['fit']:
        with (ROOT/'medians.csv').open('w') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow(['channel','threshold'])
            out.writerows(enumerate(fit().tolist()))
    elif len(sys.argv)>1:
        with (ROOT/'medians.csv').open() as f:
            MEDIANS = T.tensor([int(r['threshold']) for r in csv.DictReader(f)])
        run(int(sys.argv[1]),ROOT,POLICIES,Centered)
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==643*len(MODES)*len(POLICIES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
