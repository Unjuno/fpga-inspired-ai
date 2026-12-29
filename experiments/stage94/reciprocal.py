"""Normalize an integer Softmax denominator by a reciprocal ROM and refinement."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage93'))
from fixed_exp import T,trial,index,lookup,weights,model,evaluate

UNIT = 1<<16


def rom(address):
    mid = 1+(T.arange(1<<address,dtype=T.float64)+.5)/(1<<address)
    return (UNIT/mid).round().long()


def inverse(d,table,address,steps):
    # d is at most 128 * 1024. Compute leading-one position exactly.
    power = T.bucketize(d.contiguous(),T.tensor([1<<j for j in range(1,18)],dtype=d.dtype),
                        right=True)
    norm = (d.long()<<16)>>power
    r = table[(norm-UNIT)>>(16-address)]
    for _ in range(steps):
        prod = (norm*r+UNIT//2)>>16
        r = (r*(2*UNIT-prod)+UNIT//2)>>16
    return T.ldexp(r.float(),-power-16)


def norm_fn(address,steps):
    table = rom(address)
    mantissa = (lookup(6)*1024).round().int()
    def norm(gaps,layer):
        w = weights(index(gaps,6,23/16),mantissa,10,'nearest')
        d = w.sum(-1,keepdim=True,dtype=T.int32)
        assert int(d.max())<=131072
        return w.float()*inverse(d,table,address,steps)
    return norm


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    d = T.arange(1024,131073,dtype=T.int32)
    with (ROOT/'error.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('address steps peak_relative mean_relative worst_d'.split())
        for address in (2,4,6,8):
            for steps in (0,1,2):
                r = inverse(d,rom(address),address,steps)
                err = (r.double()*d-1).abs()
                assert (r>0).all() and float(err.max())<.12
                out.writerow([address,steps,float(err.max()),float(err.mean()),int(d[err.argmax()])])
                variants[address,steps] = model(dense,norm_fn(address,steps))
    evaluate(dense,variants,'address steps',ROOT/'raw.csv')


if __name__=='__main__':
    main()
