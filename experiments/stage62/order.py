"""Offline lane assignment for shared exponents."""
import sys
import copy
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage61'))
from block import T, trial, quant, evaluate


@T.no_grad()
def calibrate(m):
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    samples = [[] for _ in m.blocks]
    hooks = [b.ff.down.register_forward_pre_hook(
        lambda p,args,i=i:samples[i].append(args[0].flatten(0,1))) for i,b in enumerate(m.blocks)]
    for x,_ in cal:
        m(x)
    for h in hooks:
        h.remove()
    return [T.cat(s) for s in samples],cal[0][0]


def permutation(z,policy,seed):
    if policy=='native':
        return T.arange(192)
    if policy=='random':
        return T.randperm(192,generator=T.Generator().manual_seed(seed))
    if policy=='rms':
        return z.square().mean(0).argsort()
    if policy=='peak':
        return z.abs().amax(0).argsort()
    raise ValueError(policy)


@T.no_grad()
def reorder(dense,perms):
    m = copy.deepcopy(dense)
    for b,idx in zip(m.blocks,perms):
        assert T.equal(idx.sort().values,T.arange(192))
        b.ff.pack.weight.copy_(b.ff.pack.weight[T.cat([idx,idx+192])])
        b.ff.down.weight.copy_(b.ff.down.weight[:,idx])
    return m


def gated(m,bits,group):
    model = copy.deepcopy(m)
    for b in model.blocks:
        b.ff.down.register_forward_pre_hook(lambda p,args:(quant(args[0],bits,group,'pow2'),))
    return model


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    samples,x = calibrate(dense)
    ref = dense(x)
    variants = {}
    for policy in ('native','rms','peak','random'):
        for seed in (range(3) if policy=='random' else [-1]):
            perms = [permutation(z,policy,seed*10+i) for i,z in enumerate(samples)]
            m = reorder(dense,perms)
            err = float((m(x)-ref).abs().max())
            assert err<1e-4
            for bits in (4,6):
                for group in (8,32,64):
                    variants[policy,seed,bits,group,err] = gated(m,bits,group)
    evaluate(dense,variants,ROOT/'raw.csv','order seed bits group control_max_error')


if __name__=='__main__':
    main()
