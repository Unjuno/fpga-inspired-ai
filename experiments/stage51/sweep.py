"""Width and calibration sample budget for ridge-corrected FFNs."""
import sys
import csv
import copy
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage49'))
from transfer import documents, compact, trial, T


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    tests = {'archive':T.load(trial.R/'test.pt',weights_only=True)}
    for _,kind,batches in documents():
        tests.setdefault(kind,[]).extend(batches)
    refs = {k:trial.b.evaluate(dense,v) for k,v in tests.items()}
    layers = [b.ff.down for b in dense.blocks]
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed tokens width params split nll ref'.split())
        for seed in range(34101,34105):
            cal = T.load(trial.R/f'input_A_{seed}.pt',weights_only=True)[:2]
            samples = {p:[] for p in layers}
            def capture(p,args):
                samples[p].append(args[0].flatten(0,1))
            handles = [p.register_forward_pre_hook(capture) for p in layers]
            for x,_ in cal:
                dense(x)
            for h in handles:
                h.remove()
            for n in (96,384,2304):
                for width in (16,32,48,64,80,96,128,144):
                    m = copy.deepcopy(dense)
                    for i,p in enumerate(layers):
                        z = T.cat(samples[p])[:n]
                        assert len(z)==n
                        score = z.square().mean(0).view(-1,8).sum(1)
                        keep = T.ones(24,dtype=T.bool)
                        keep[score.topk(24-width//8,largest=False).indices]=False
                        idx = T.where(keep.repeat_interleave(8))[0]
                        ff = compact.Narrow(dense.blocks[i].ff,idx)
                        a = z[:,idx].double()
                        residual = p(z).double()-a@ff.down.weight.double().T
                        gram = a.T@a
                        gram.diagonal().add_(.001*gram.diag().mean())
                        ff.down.weight.add_(T.linalg.solve(gram,a.T@residual).T.float())
                        m.blocks[i].ff = ff
                    params = sum(p.numel() for p in m.parameters())
                    assert params==446112-3*3*96*(192-width)
                    for split,bs in tests.items():
                        out.writerow([seed,n,width,params,split,trial.b.evaluate(m,bs),refs[split]])


if __name__=='__main__':
    main()
