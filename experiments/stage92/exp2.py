"""Causal attention with a base-two exponential table and shifts."""
from pathlib import Path
import sys
import copy
import csv
import math
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage61'))
from block import T,trial,domains


def model(dense,normalize):
    m = copy.deepcopy(dense)
    for layer,b in enumerate(m.blocks):
        def aggregates(x,cache=None,offset=0,att=b.att,layer=layer):
            assert cache is None and offset==0
            q,k,v = att.project(x,0)
            k = k.repeat_interleave(2,1)
            v = v.repeat_interleave(2,1)
            scores = (q@k.transpose(-1,-2))*(24**-.5)
            mask = T.ones(scores.shape[-2:],dtype=T.bool).triu(1)
            scores.masked_fill_(mask,-T.inf)
            gaps = scores.amax(-1,keepdim=True)-scores
            p = normalize(gaps,layer)
            return (p@v).transpose(1,2)
        b.att.aggregates = aggregates
    return m


def index(gaps,f,coef):
    # Sentinel 128 also covers masked positions and negligible tails.
    return (gaps*(coef*(1<<f))).clamp_max(128<<f).round().int()


def lookup(f):
    return T.exp2(-T.arange(1<<f,dtype=T.float64)/(1<<f))


def approx(f,coef):
    table = lookup(f).float()
    def norm(gaps,layer):
        code = index(gaps,f,coef)
        w = T.ldexp(table[code%len(table)],-(code>>f))
        w.masked_fill_(code==(128<<f),0.)
        return w/w.sum(-1,keepdim=True)
    return norm


@T.no_grad()
def evaluate(dense,variants,fields,path):
    with path.open('w') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(fields.split()+'domain tokens kl flips delta_nll peak'.split())
        for domain,bs in domains().items():
            stats = {key:[0.,0,0.,0.] for key in variants}
            n = 0
            for x,y in bs:
                ref = dense(x)
                a = ref.double().log_softmax(-1)
                prob,top = a.exp(),a.argmax(-1)
                n += y.numel()
                for key,m in variants.items():
                    logits = m(x)
                    b = logits.double().log_softmax(-1)
                    diff = a-b
                    s = stats[key]
                    s[0] += float((prob*diff).sum())
                    s[1] += int((top!=b.argmax(-1)).sum())
                    s[2] += float(diff.gather(-1,y.unsqueeze(-1)).sum())
                    s[3] = max(s[3],float((ref-logits).abs().max()))
            for key,(kl,flips,loss,peak) in stats.items():
                writer.writerow([*key,domain,n,kl/n,flips,loss/n,peak])
            file.flush()


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {('explicit',-1,0):model(dense,lambda gaps,i:(-gaps).softmax(-1))}
    for label,coef in [('unit',1.),('shift',1.5),('fine',23/16),('log2e',math.log2(math.e))]:
        for f in (0,2,4,6,8):
            variants[label,f,1<<f] = model(dense,approx(f,coef))
    evaluate(dense,variants,'coefficient fraction entries',ROOT/'raw.csv')


if __name__=='__main__':
    main()
