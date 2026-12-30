"""Choose sign taps by approximating byte-distance contrasts on earlier text."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage287'))
from subsample import Compact,T,run,MODES
from anchors import trial,both

WIDTHS = (8,16,32)
POLICIES = [f'{kind}{w}' for w in WIDTHS for kind in ('free','local')]


@T.no_grad()
def fit():
    model = trial.make('A',34101,'eager').eval()
    x = both()[1][:319]
    features = []
    for batch in x.split(32):
        h = model.emb(batch)
        for block in model.blocks:
            h = block(h)
        features.append(model.norm(h[:,63:95]))
    x = T.cat(features)
    q = (x/(x.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127)).round()
    def contrast(a):
        diff = T.stack([(a[:,4:]-a[:,4-j:32-j]).abs() for j in range(1,5)],2)
        return (diff-diff.mean(2,keepdim=True)).reshape(-1,96).double()
    signs = contrast((x>=0).float())
    target = contrast(q).sum(1)
    target *= signs.mean(1).norm()/target.norm()
    gram = signs.T@signs
    cross = signs.T@target
    maps = {}
    for width in WIDTHS:
        for kind in ('free','local'):
            eligible = T.ones(96,dtype=T.bool)
            selected = []
            cost = gram.diag().clone()
            for step in range(1,width+1):
                loss = (cost-2*step*cross).masked_fill(~eligible,float('inf'))
                i = int(loss.argmin())
                selected.append(i)
                cost += 2*gram[i]
                group = 96//width if kind=='local' else 1
                eligible[i//group*group:(i//group+1)*group] = False
            maps[f'{kind}{width}'] = sorted(selected)
    return maps


class Placed(Compact):
    def __init__(self,policy,n):
        super().__init__(policy,n)
        self.channels = T.tensor(MAPS[policy])


if __name__=='__main__':
    if sys.argv[1:] == ['fit']:
        with (ROOT/'channels.csv').open('w') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow(['policy','channel'])
            for name,indices in fit().items():
                out.writerows((name,i) for i in indices)
    elif len(sys.argv)>1:
        MAPS = {p:[] for p in POLICIES}
        with (ROOT/'channels.csv').open() as f:
            for r in csv.DictReader(f):
                MAPS[r['policy']].append(int(r['channel']))
        run(int(sys.argv[1]),ROOT,POLICIES,Placed)
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==643*len(MODES)*len(POLICIES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
