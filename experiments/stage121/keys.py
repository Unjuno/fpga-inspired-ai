"""Feed signed common-scale score keys to a deterministic bank selector."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage116'))
from readout import T,setup,quant


def encode(dot,scale,bits):
    # Integer multiplication by a 12-bit relative scale and round half up.
    shift = 34-bits
    product = dot.long()*scale
    key = (product+(1<<(shift-1)))>>shift
    assert key.min()>=-(1<<(bits-1)) and key.max()<(1<<(bits-1))
    return key


def ordered(scores):
    # Resolve boundary ties in ascending vocabulary order.
    return scores.argsort(dim=1,descending=True,stable=True)[:,:5].sort().values


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input bits depth tokens missing errors tied'.split())
        for seed,w,layouts,test in setup():
            if not seed:
                continue
            p = layouts['refit']
            b,s = quant(w,8)
            scale = (4095*s.T/s.max()).round().long()
            for key,h,_ in test:
                dense = h@w.T
                ref = ordered(dense)
                dot = quant(h,8)[0]@b.T
                for bits in (12,20,24):
                    score = encode(dot,scale,bits)
                    packed = (score[:,p]<<11)+(2047-p)
                    v = packed.view(len(h),128,16).topk(2,dim=1).values
                    for d in (1,2):
                        top = v[:,:d].flatten(1).topk(9).values
                        ids = (2047-(top[:,:8]&2047)).sort().values
                        missing = ~(ref[:,:,None]==ids[:,None,:]).any(-1).all(-1)
                        dots = T.bmm(w[ids],h.unsqueeze(-1)).squeeze(-1)
                        sel = ids.gather(1,ordered(dots)).sort().values
                        err = (sel!=ref).any(-1)
                        ties = (top[:,7]>>11)==(top[:,8]>>11)
                        out.writerow([seed,key,bits,d,len(h),int(missing.sum()),int(err.sum()),int(ties.sum())])
            f.flush()


if __name__=='__main__':
    main()
