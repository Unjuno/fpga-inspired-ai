"""Apply the mapped gap format and reciprocal approximation together."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage94'))
from reciprocal import T,trial,model,evaluate,lookup,weights,rom,inverse


def norm_fn(bits,mode,steps):
    table = (lookup(6)*(1<<bits)).round().int()
    reciprocal = rom(4)
    def norm(gaps,layer):
        gap = (gaps*256).round().clamp(0,4095).int()
        product = gap*23
        code = (product+31+((product>>6)&1))>>6
        w = weights(code,table,bits,mode)
        assert not w[gaps.isinf()].any()
        d = w.sum(-1,keepdim=True,dtype=T.int32)
        if steps<0:
            return w.float()/d
        return w.float()*inverse(d,reciprocal,4,steps)
    return norm


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {(b,m,s):model(dense,norm_fn(b,m,s)) for b in (6,10)
                for m in ('floor','nearest') for s in (-1,0,1,2)}
    evaluate(dense,variants,'bits mode steps',ROOT/'raw.csv')


if __name__=='__main__':
    main()
