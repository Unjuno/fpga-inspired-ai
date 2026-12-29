"""Bank-aware sparse dot-product mapping on stage 34 projections."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'stage34'))
import trial
T = trial.T
T.set_num_threads(1)


def prune(w, banks, divisor, layout, balanced):
    rows, width = w.shape
    k = width//divisor
    assert width%divisor == k%banks == 0
    addr = T.arange(width)
    bank = addr % banks
    if layout == 'xor':
        bank ^= (addr//banks) % banks
    order = bank.argsort(stable=True)
    groups = banks if balanced else 1
    scores = w.abs()[:,order].reshape(rows,groups,-1)
    idx = scores.argsort(dim=-1,descending=True,stable=True)[:,:,:k//groups]
    mask = T.zeros_like(scores,dtype=T.bool).scatter_(2,idx,True).reshape(rows,width)
    load = mask.reshape(rows,banks,-1).sum(2)
    assert (load.sum(1)==k).all()
    cycles = int(load.amax(1).sum())
    if balanced:
        assert cycles == rows*k//banks
    return w*mask[:,order.argsort()], cycles, rows*k


@T.no_grad()
def main():
    test = T.load(trial.R/'test.pt',weights_only=True)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('family divisor banks layout balanced retained cycles mse nll ref'.split())
        for family in ('att','ff','both'):
            m = trial.make('A',34101,'eager')
            ref = trial.b.evaluate(m,test)
            layers = [(p,p.clone()) for n,p in m.named_parameters()
                      if n.startswith('blocks.') and p.ndim==2 and
                      (family=='both' or f'.{family}.' in n)]
            for divisor in (2,4,8):
                for banks in (2,4):
                    for layout in ('cyclic','xor'):
                        for balanced in (False,True):
                            cycles = retained = size = 0
                            err = 0.
                            for p,w in layers:
                                q,c,k = prune(w,banks,divisor,layout,balanced)
                                p.copy_(q)
                                err += float((q-w).square().sum())
                                size += w.numel()
                                cycles += c
                                retained += k
                            out.writerow([family,divisor,banks,layout,int(balanced),
                                          retained,cycles,err/size,trial.b.evaluate(m,test),ref])


if __name__ == '__main__':
    main()
