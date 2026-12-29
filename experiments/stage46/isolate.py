"""FFN operand isolation after the gated product, before down projection."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage34'))
import trial
T = trial.T
T.set_num_threads(1)


@T.no_grad()
def main():
    model = trial.make('A',34101,'eager').eval()
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    test = T.load(trial.R/'test.pt',weights_only=True)
    ref = trial.b.evaluate(model,test)
    layers = [b.ff.down for b in model.blocks]
    samples = {p:[] for p in layers}

    def capture(p,args):
        samples[p].append(args[0].flatten(0,1))

    handles = [p.register_forward_pre_hook(capture) for p in layers]
    for x,_ in cal:
        model(x)
    for h in handles:
        h.remove()
    data = {p:T.cat(samples[p]) for p in layers}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('group order fraction threshold0 threshold1 threshold2 skip nll ref'.split())
        for size in (1,4,8,16,32):
            for order in ('native','rms','random'):
                gen = T.Generator().manual_seed(46)
                perm = {}
                for p,z in data.items():
                    perm[p] = {'native':T.arange(z.shape[1]),
                               'rms':z.square().mean(0).argsort(),
                               'random':T.randperm(z.shape[1],generator=gen)}[order]

                def score(p,z):
                    return z[...,perm[p]].reshape(-1,192//size,size).abs().amax(-1)

                for frac in (0.,.125,.25,.5):
                    cuts = {p:float(T.quantile(score(p,z),frac)) if frac else 0.
                            for p,z in data.items()}
                    counts = [0,0]
                    def gate(p,args):
                        z = args[0]
                        off = score(p,z)<cuts[p]
                        counts[0] += int(off.sum())
                        counts[1] += off.numel()
                        mask = off.repeat_interleave(size,dim=-1)[:,perm[p].argsort()]
                        return (z.masked_fill(mask.reshape_as(z),0.),)
                    handles = [p.register_forward_pre_hook(gate) for p in layers]
                    nll = trial.b.evaluate(model,test)
                    for h in handles:
                        h.remove()
                    if frac==0:
                        assert nll==ref and counts[0]==0
                    out.writerow([size,order,frac,*cuts.values(),counts[0]/counts[1],nll,ref])


if __name__=='__main__':
    main()
