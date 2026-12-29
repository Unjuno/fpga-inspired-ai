"""Block floating point at the FFN product-to-down interface."""
import csv
import sys
from pathlib import Path
import copy
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage49'))
from transfer import T, trial, documents


def quant(z,bits,group,mode):
    limit = (1<<(bits-1))-1
    a = z.reshape(-1,group)
    scale = a.abs().amax(1,keepdim=True)/limit
    scale = T.where(scale==0,1.,scale)
    if mode=='pow2':
        exponent = scale.log2().ceil()
        assert (exponent>=-128).all() and (exponent<=127).all()
        scale = T.exp2(exponent)
    else:
        assert mode=='float'
    q = (a/scale).round().clamp(-limit,limit)
    return (q*scale).reshape_as(z)


def domains():
    tests = {'archive':T.load(trial.R/'test.pt',weights_only=True)}
    for _,kind,batches in documents():
        tests.setdefault(kind,[]).extend(batches)
    return tests


@T.no_grad()
def evaluate(teacher,variants,path,fields):
    with path.open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(fields.split()+'domain tokens kl flips delta_nll'.split())
        for domain,bs in domains().items():
            totals = {key:[0.,0,0.] for key in variants}
            n = 0
            for x,y in bs:
                a = teacher(x).log_softmax(-1)
                prob = a.exp()
                top = a.argmax(-1)
                n += y.numel()
                for key,m in variants.items():
                    b = m(x).log_softmax(-1)
                    diff = a-b
                    s = totals[key]
                    s[0] += float((prob*diff).sum(dtype=T.float64))
                    s[1] += int((top!=b.argmax(-1)).sum())
                    s[2] += float(diff.gather(-1,y.unsqueeze(-1)).sum(dtype=T.float64))
            for key,s in totals.items():
                out.writerow([*key,domain,n,*(v/n for v in s)])
            f.flush()


def variant(dense,bits,group,mode):
    m = copy.deepcopy(dense)
    for b in m.blocks:
        b.ff.down.register_forward_pre_hook(lambda p,args:(quant(args[0],bits,group,mode),))
    return m


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    for bits in (4,6,8):
        for group in (4,8,16,32,64,192):
            for mode in ('pow2','float'):
                payload = bits+(8 if mode=='pow2' else 32)/group
                variants[bits,group,mode,payload] = variant(dense,bits,group,mode)
    evaluate(dense,variants,ROOT/'raw.csv','bits group mode bits_per_value')


if __name__=='__main__':
    main()
