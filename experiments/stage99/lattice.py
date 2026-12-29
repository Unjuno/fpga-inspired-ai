"""Round each running reference up to an integral log2 unit for shift-only rescaling."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage98'))
from online import T,trial,evaluate,replace,blocks,weights,lookup


def grid(scores):
    # One integer unit represents 1/64 of a base-two exponent.
    return (scores*92).round()


def lattice(q,k,v,size,reverse,table,bits,quantum):
    high = T.full_like(q[...,:1],-T.inf)
    den = T.zeros_like(high)
    acc = T.zeros_like(q)
    for scores,values in blocks(q,k,v,size,reverse):
        z = grid(scores)
        top = z.amax(-1,keepdim=True)
        peak = T.maximum(high,(top/quantum).ceil()*quantum)
        safe = T.where(peak.isfinite(),peak,0.)
        factor = T.exp2((high-safe)/64)
        codes = (safe-z).clamp(0,8192).int()
        w = weights(codes,table,bits,'nearest').float()
        den = den*factor+w.sum(-1,keepdim=True)
        acc = acc*factor+w@values
        high = peak
    assert (den>0).all()
    return acc/den


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    for bits in (6,7,10,11):
        table = (lookup(6)*(1<<bits)).round().int()
        for quantum in (1,16,64):
            for reverse in (False,True):
                key = bits,quantum,int(reverse)
                variants[key] = replace(dense,lambda q,k,v,b=bits,t=table,h=quantum,r=reverse:
                                         lattice(q,k,v,16,r,t,b,h))
    evaluate(dense,variants,'bits quantum reverse',ROOT/'raw.csv')


if __name__=='__main__':
    main()
