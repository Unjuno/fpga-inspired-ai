"""Integer exponential weights with truncating or nearest right shifts."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage92'))
from exp2 import T,trial,index,lookup,model,evaluate


def weights(codes,table,bits,mode):
    exponent = (codes>>6).clamp_max(bits+2)
    mantissa = table[codes&63]
    if mode=='nearest':
        mantissa = mantissa+((1<<exponent)>>1)
    else:
        assert mode=='floor'
    return mantissa>>exponent


def normalizer(bits,mode,counts):
    table = (lookup(6)*(1<<bits)).round().int()
    def norm(gaps,i):
        w = weights(index(gaps,6,23/16),table,bits,mode)
        denom = w.sum(-1,keepdim=True,dtype=T.int32)
        assert int(denom.min())>=1<<bits
        counts[0] += int(((w==0)&gaps.isfinite()).sum())
        counts[1] += int(gaps.isfinite().sum())
        counts[2] = max(counts[2],int(denom.max()))
        return w.float()/denom
    return norm


def main():
    dense = trial.make('A',34101,'eager').eval()
    stats = {}
    variants = {}
    for bits in (4,6,8,10,12,16):
        for mode in ('floor','nearest'):
            key = (bits,mode)
            stats[key] = [0,0,0]
            variants[key] = model(dense,normalizer(bits,mode,stats[key]))
    evaluate(dense,variants,'fraction mode',ROOT/'raw.csv')
    with (ROOT/'counts.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('fraction mode zeros valid peak_sum'.split())
        for key,values in stats.items():
            out.writerow([*key,*values])


if __name__=='__main__':
    main()
