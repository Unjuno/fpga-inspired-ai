"""Local least-squares repair after structural pruning."""
import csv
import copy
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage49'))
from transfer import documents, compact, T, trial


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    tests = {'archive':T.load(trial.R/'test.pt',weights_only=True)}
    for _,kind,batches in documents():
        tests.setdefault(kind,[]).extend(batches)
    layers = [b.ff.down for b in dense.blocks]
    samples = {p:[] for p in layers}
    def capture(p,args):
        samples[p].append(args[0].flatten(0,1))
    handles = [p.register_forward_pre_hook(capture) for p in layers]
    for x,_ in cal:
        dense(x)
    for h in handles:
        h.remove()
    refs = {k:trial.b.evaluate(dense,v) for k,v in tests.items()}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('removed fit ridge split nll ref train_mse'.split())
        for removed in (48,96):
            for fit,ridge in [('none',0),('bias',0),('diagonal',0),
                              ('ridge',.001),('ridge',.1),('ridge',1.)]:
                m = copy.deepcopy(dense)
                errors = []
                for i,p in enumerate(layers):
                    z = T.cat(samples[p])
                    score = z.square().mean(0).view(-1,8).sum(1)
                    keep = T.ones(24,dtype=T.bool)
                    keep[score.topk(removed//8,largest=False).indices]=False
                    idx = T.where(keep.repeat_interleave(8))[0]
                    ff = compact.Narrow(dense.blocks[i].ff,idx)
                    a = z[:,idx].double()
                    y = p(z).double()
                    residual = y-a@ff.down.weight.double().T
                    if fit=='bias':
                        ff.down.bias = T.nn.Parameter(residual.mean(0).float())
                    elif fit=='diagonal':
                        pred = y-residual
                        gain = (pred*y).sum(0)/pred.square().sum(0).clamp_min(1e-12)
                        ff.down.weight.mul_(gain.float()[:,None])
                    elif fit=='ridge':
                        gram = a.T@a
                        reg = ridge*gram.diag().mean()
                        gram.diagonal().add_(reg)
                        delta = T.linalg.solve(gram,a.T@residual)
                        ff.down.weight.add_(delta.T.float())
                    errors.append(float((ff.down(a.float())-y).square().mean()))
                    m.blocks[i].ff = ff
                for split,bs in tests.items():
                    out.writerow([removed,fit,ridge,split,trial.b.evaluate(m,bs),
                                  refs[split],sum(errors)/3])


if __name__=='__main__':
    main()
