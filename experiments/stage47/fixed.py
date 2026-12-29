"""Compare dynamic gating to static removal at matched cardinality."""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage34'))
import trial
T = trial.T
T.set_num_threads(1)


@T.no_grad()
def main():
    test = T.load(trial.R/'test.pt',weights_only=True)
    model = trial.make('A',34101,'eager').eval()
    ref = trial.b.evaluate(model,test)
    layers = [b.ff.down for b in model.blocks]
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('cal_seed group order removed policy nll ref'.split())
        for seed in range(34101,34105):
            cal = T.load(trial.R/f'input_A_{seed}.pt',weights_only=True)[:2]
            samples = {p:[] for p in layers}
            def capture(p,args):
                samples[p].append(args[0].flatten(0,1))
            handles = [p.register_forward_pre_hook(capture) for p in layers]
            for x,_ in cal:
                model(x)
            for h in handles:
                h.remove()
            rms2 = {p:T.cat(samples[p]).square().mean(0) for p in layers}
            for size in (4,8,16):
                for order in ('native','rms'):
                    perm = {p:v.argsort() if order=='rms' else T.arange(192)
                            for p,v in rms2.items()}
                    for removed in (48,96):
                        for policy in ('static','max','energy','weighted'):
                            def gate(p,args):
                                z = args[0]
                                a = z[...,perm[p]].reshape(-1,192//size,size)
                                if policy=='static':
                                    score = rms2[p][perm[p]].reshape(1,-1,size).sum(-1)
                                elif policy=='max':
                                    score = a.abs().amax(-1)
                                elif policy=='energy':
                                    score = a.square().sum(-1)
                                else:
                                    w = p.weight[:,perm[p]].square().sum(0)
                                    score = (a.square()*w.reshape(-1,size)).sum(-1)
                                idx = score.topk(removed//size,largest=False).indices
                                mask = T.zeros_like(score,dtype=T.bool).scatter_(1,idx,True)
                                assert (mask.sum(1)*size==removed).all()
                                gated = a.masked_fill(mask.unsqueeze(-1),0.)
                                return (gated.reshape(-1,192)[:,perm[p].argsort()].reshape_as(z),)
                            handles = [p.register_forward_pre_hook(gate) for p in layers]
                            nll = trial.b.evaluate(model,test)
                            for h in handles:
                                h.remove()
                            out.writerow([seed,size,order,removed,policy,nll,ref])


if __name__=='__main__':
    main()
