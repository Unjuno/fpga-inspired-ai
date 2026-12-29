"""Count prefix excursions hidden by cancellation."""
import csv
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage69'))
from overflow import T,trial,domains,Down,shift


def terms(z,p):
    a = z.numpy().reshape(-1,12,16)
    scale = abs(a).max(axis=2,keepdims=True)/31
    e = np.ceil(np.log2(np.where(scale==0,1.,scale))).astype(np.int32)
    q = np.rint(np.ldexp(a,-e)).clip(-31,31).astype(np.int32)
    w = Down(p,16,0,'wide').q.reshape(96,12,16).transpose(1,2,0)
    partial = (q.transpose(1,0,2)@w).transpose(1,0,2)
    return shift(partial,e.max(1,keepdims=True)-e,'even')


def census(t,order):
    total = t.sum(axis=1,dtype=np.int32)
    s = np.zeros_like(total)
    low = s.copy()
    high = s.copy()
    for j in order:
        s += t[:,j]
        np.minimum(low,s,out=low)
        np.maximum(high,s,out=high)
    np.testing.assert_array_equal(s,total)
    # All positives first or all negatives first attain extrema across permutations.
    maxsum = np.maximum(t,0).sum(axis=1,dtype=np.int32)
    minsum = total-maxsum
    for bits in (15,16,17,18):
        bound = 1<<(bits-1)
        final = (total>=bound)|(total< -bound)
        any_prefix = (high>=bound)|(low< -bound)
        possible = (maxsum>=bound)|(minsum< -bound)
        assert np.all(~final|any_prefix) and np.all(~any_prefix|possible)
        yield [bits,total.size,final.sum(),any_prefix.sum(),possible.sum()]


@T.no_grad()
def main():
    m = trial.make('A',34101,'eager').eval()
    layers = [b.ff.down for b in m.blocks]
    orders = {'native':list(range(12)),'reverse':list(reversed(range(12)))}
    for seed in range(3):
        orders[f'random{seed}'] = np.random.default_rng(seed).permutation(12)
    with (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('domain layer order bits values final prefix possible'.split())
        for domain,bs in domains().items():
            samples = {p:[] for p in layers}
            def hook(p,args):
                samples[p].append(args[0].flatten(0,1))
            handles = [p.register_forward_pre_hook(hook) for p in layers]
            for x,_ in bs:
                m(x)
            for h in handles:
                h.remove()
            for i,p in enumerate(layers):
                t = terms(T.cat(samples[p]),p)
                for name,order in orders.items():
                    for row in census(t,order):
                        writer.writerow([domain,i,name,*row])
                f.flush()


if __name__=='__main__':
    main()
