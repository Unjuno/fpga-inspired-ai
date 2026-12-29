"""Exploit the multiplicative gate to fold per-lane binary shifts into weights."""
import copy
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for stage in (62,38):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from order import calibrate, reorder, permutation, gated, T, trial, evaluate
import digits


@T.no_grad()
def balance(m,samples,alpha):
    shifts = []
    for b,z in zip(m.blocks,samples):
        rms = z.square().mean(0).sqrt().clamp_min(1e-12)
        shift = ((rms.log2()-rms.log2().median())*alpha).round().clamp(-8,8)
        factor = T.exp2(shift)
        b.ff.pack.weight[192:].div_(factor[:,None])
        b.ff.down.weight.mul_(factor[None,:])
        shifts.append(shift)
    return int(T.cat(shifts).abs().max())


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    samples,x = calibrate(dense)
    ref = dense(x)
    variants = {}
    for order in ('native','rms'):
        perms = [permutation(z,order,-1) for z in samples]
        for alpha in (0.,.25,.5,.75,1.):
            model = copy.deepcopy(dense)
            peak = balance(model,samples,alpha)
            model = reorder(model,perms)
            err = float((model(x)-ref).abs().max())
            assert err<1e-4
            for wb in (32,8,4):
                m = copy.deepcopy(model)
                if wb!=32:
                    mapping,_ = digits.table(wb,True,0)
                    for name,p in m.named_parameters():
                        if '.ff.' in name and p.ndim==2:
                            q,scale = digits.quant(p,wb,mapping)
                            p.copy_(q*scale)
                variants[order,alpha,peak,wb,err] = gated(m,4,32)
    evaluate(dense,variants,ROOT/'raw.csv','order alpha max_shift weight_bits control_max_error')


if __name__=='__main__':
    main()
