"""Quantize the producer before or after downstream local repair."""
import csv
import sys
import copy
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage53'))
from combine import T, trial, measure, documents, compress, digits


def capture(model,cal):
    inputs = [[] for _ in model.blocks]
    handles = [b.ff.down.register_forward_pre_hook(
        lambda p,args,i=i:inputs[i].append(args[0].flatten(0,1)))
        for i,b in enumerate(model.blocks)]
    for x,_ in cal:
        model(x)
    for h in handles:
        h.remove()
    return [T.cat(values) for values in inputs]


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    tests = {'archive':T.load(trial.R/'test.pt',weights_only=True)}
    for _,kind,batches in documents():
        tests.setdefault(kind,[]).extend(batches)
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    targets = [b.ff.down(z).double() for b,z in zip(dense.blocks,capture(dense,cal))]
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('width bits policy adds domain tokens kl flips delta_nll'.split())
        for width in (32,64,96):
            base = compress(dense,width)
            for bits in (3,4,5):
                mapping,counts = digits.table(bits,True,0)
                def apply(p):
                    q,scale = digits.quant(p,bits,mapping)
                    p.copy_(q*scale)
                    return int((counts[q.abs()].sum(1)-1).clamp_min(0).sum())
                for policy in ('standard','parallel','sequential'):
                    m = copy.deepcopy(base)
                    adds = sum(apply(b.ff.pack.weight) for b in m.blocks)
                    inputs = capture(m,cal)
                    for i,b in enumerate(m.blocks):
                        p = b.ff.down.weight
                        if policy!='standard':
                            if policy=='sequential' and i:
                                inputs = capture(m,cal)
                            a = inputs[i].double()
                            gram = a.T@a
                            gram.diagonal().add_(.001*gram.diag().mean())
                            residual = targets[i]-a@p.double().T
                            p.add_(T.linalg.solve(gram,a.T@residual).T.float())
                        adds += apply(p)
                    for domain,bs in tests.items():
                        out.writerow([width,bits,policy,adds,domain,*measure(dense,m,bs)])
                    f.flush()


if __name__=='__main__':
    main()
