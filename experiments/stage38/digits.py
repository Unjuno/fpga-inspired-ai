"""Constant multiplier recoding and constrained weight codebooks."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'stage34'))
import trial

T = trial.T
T.set_num_threads(1)


def recode(x, signed):
    terms = []
    i = 0
    while x:
        if x & 1:
            sign = 2-x%4 if signed else 1
            terms.append(sign*(1 << i))
            x -= sign
        x >>= 1
        i += 1
    return terms


def table(bits, signed, limit):
    bound = 2**(bits-1)-1
    terms = [recode(i, signed) for i in range(bound+1)]
    for i, row in enumerate(terms):
        assert sum(row) == i
        assert all(abs(a)*2 < abs(b) for a,b in zip(row,row[1:])) or not signed
    counts = T.tensor(list(map(len, terms)))
    valid = [i for i in range(bound+1) if not limit or counts[i] <= limit]
    nearest = [min(valid, key=lambda v: abs(v-i)) for i in range(bound+1)]
    return T.tensor(nearest), counts


def quant(w, bits, mapping):
    scale = w.abs().amax(1, keepdim=True).clamp_min(1e-12)/(2**(bits-1)-1)
    q = (w/scale).round().long()
    return q.sign()*mapping[q.abs()], scale


@T.no_grad()
def main():
    test = T.load(trial.R/'test.pt', weights_only=True)
    configs = [(bits, signed, 0) for bits in (3,4,5,6,7,8) for signed in (False,True)]
    configs += [(8, signed, k) for signed in (False,True) for k in (1,2,3)]
    with (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('family bits signed limit weights nonzero terms adds mse nll ref'.split())
        for family in ('attention','ffn','both'):
            m = trial.make('A', 34101, 'eager')
            ref = trial.b.evaluate(m, test)
            layers = [(p,p.clone()) for n,p in m.named_parameters()
                      if n.startswith('blocks.') and p.ndim == 2 and
                      (family == 'both' or (family == 'attention') == ('.att.' in n))]
            for bits, signed, limit in configs:
                mapping, counts = table(bits, signed, limit)
                size = nz = terms = adds = 0
                error = 0.
                for p,w in layers:
                    q,scale = quant(w,bits,mapping)
                    p.copy_(q*scale)
                    costs = counts[q.abs()]
                    size += w.numel()
                    nz += int(q.count_nonzero())
                    terms += int(costs.sum())
                    adds += int((costs.sum(1)-1).clamp_min(0).sum())
                    error += float((p-w).square().sum())
                writer.writerow([family,bits,int(signed),limit,size,nz,terms,adds,
                                 error/size,trial.b.evaluate(m,test),ref])


if __name__ == '__main__':
    main()
