"""Blockwise causal attention with mapped fixed-point exponential weights."""
from pathlib import Path
import sys
import copy
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage97'))
from combined import T,trial,weights,lookup,evaluate


def exponential(bits):
    table = (lookup(6)*(1<<bits)).round().int()
    def exp(gaps):
        gap = (gaps*256).round().clamp(0,4095).int()
        product = gap*23
        code = (product+31+((product>>6)&1))>>6
        return weights(code,table,bits,'nearest').float()/(1<<bits)
    return exp


def blocks(q,k,v,size,reverse):
    positions = T.arange(q.size(2))
    starts = list(range(0,k.size(2),size))
    for start in (reversed(starts) if reverse else starts):
        stop = start+size
        s = (q@k[:,:,start:stop].transpose(-1,-2))*(24**-.5)
        mask = positions[:,None]<positions[None,start:stop]
        yield s.masked_fill_(mask,-T.inf),v[:,:,start:stop]


def stream(q,k,v,size,reverse,exp,policy):
    high = T.full_like(q[...,:1],-T.inf)
    den = T.zeros_like(high)
    acc = T.zeros_like(q)
    for scores,values in blocks(q,k,v,size,reverse):
        peak = T.maximum(high,scores.amax(-1,keepdim=True))
        # A reversed traversal may initially see only masked keys.
        safe = T.where(peak.isfinite(),peak,0.)
        gap = safe-high
        factor = exp(gap) if policy=='mapped' else (-gap).exp()
        w = exp(safe-scores)
        den = den*factor+w.sum(-1,keepdim=True)
        acc = acc*factor+w@values
        high = peak
    assert (den>0).all()
    return acc/den


def replace(dense,fn):
    m = copy.deepcopy(dense)
    for b in m.blocks:
        def aggregates(x,cache=None,offset=0,att=b.att):
            assert cache is None and offset==0
            q,k,v = att.project(x,0)
            return fn(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1)).transpose(1,2)
        b.att.aggregates = aggregates
    return m


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    for bits in (6,10):
        exp = exponential(bits)
        for size in (8,32,128):
            for rev in ([False,True] if size<128 else [False]):
                for policy in (['mapped','exact'] if size<128 else ['mapped']):
                    key = (bits,size,int(rev),policy)
                    variants[key] = replace(dense,lambda q,k,v,s=size,r=rev,e=exp,p=policy:
                                            stream(q,k,v,s,r,e,p))
    evaluate(dense,variants,'bits size reverse rescale',ROOT/'raw.csv')


if __name__=='__main__':
    main()
