"""Track effective attention probabilities across running reference changes."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage98'))
from online import T,trial,replace,exponential
from block import domains


def effective(scores,size,sequence,exp):
    high = T.full_like(scores[...,:1],-T.inf)
    factors = []
    for i in sequence:
        block = scores[...,i:i+size]
        peak = T.maximum(high,block.amax(-1,keepdim=True))
        safe = T.where(peak.isfinite(),peak,0.)
        factors.append((i,exp(safe-high),exp(safe-block)))
        high = peak
    # Reconstruct the final weight of each token by multiplying the
    # correction factors applied to its block after arrival.
    weights = T.zeros_like(scores)
    scale = T.ones_like(high)
    for i,f,w in reversed(factors):
        weights[...,i:i+size] = w*scale
        scale = scale*f
    return weights/weights.sum(-1,keepdim=True)


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain layer bits order rows valid zeros lost_mass tv'.split())
        for domain,bs in domains().items():
            totals = {}
            layer = 0
            def observe(q,k,v):
                nonlocal layer
                scores = (q@k.transpose(-1,-2))*(24**-.5)
                scores.masked_fill_(T.ones(scores.shape[-2:],dtype=T.bool).triu(1),-T.inf)
                ref = scores.softmax(-1)
                valid = scores.isfinite()
                starts = list(range(0,q.size(2),8))
                for bits in (6,10):
                    exp = exponential(bits)
                    for name,order in [('forward',starts),('reverse',starts[::-1]),
                                       ('interleave',starts[::2]+starts[1::2])]:
                        p = effective(scores,8,order,exp)
                        assert p.isfinite().all() and not p[~valid].any()
                        s = totals.setdefault((layer,bits,name),[0,0,0,0.,0.])
                        s[0] += p.numel()//p.shape[-1]
                        s[1] += int(valid.sum())
                        s[2] += int(((p==0)&valid).sum())
                        s[3] += float((ref*(p==0)).sum(dtype=T.float64))
                        s[4] += .5*float(abs(ref-p).sum(dtype=T.float64))
                layer += 1
                return T.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
            m = replace(dense,observe)
            for x,_ in bs:
                layer = 0
                m(x)
                assert layer==3
            for key,(rows,n,zeros,mass,tv) in totals.items():
                out.writerow([domain,*key,rows,n,zeros,mass/rows,tv/rows])
            f.flush()


if __name__=='__main__':
    main()
