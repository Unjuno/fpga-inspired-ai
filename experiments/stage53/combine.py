"""Post-repair quantization with signed-digit limits on all FFN matrices."""
import csv
import copy
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for stage in (38,49,52):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from fidelity import measure, documents, compact, trial, T
import digits


@T.no_grad()
def compress(dense,width):
    m = copy.deepcopy(dense)
    if width==192:
        return m
    layers = [b.ff.down for b in dense.blocks]
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    samples = {p:[] for p in layers}
    def capture(p,args):
        samples[p].append(args[0].flatten(0,1))
    handles = [p.register_forward_pre_hook(capture) for p in layers]
    for x,_ in cal:
        dense(x)
    for h in handles:
        h.remove()
    for i,p in enumerate(layers):
        z = T.cat(samples[p])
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
    return m.eval()


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    tests = {'archive':T.load(trial.R/'test.pt',weights_only=True)}
    for _,kind,batches in documents():
        tests.setdefault(kind,[]).extend(batches)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('width bits limit weights adds domain tokens kl flips delta_nll'.split())
        for width in (32,48,64,96,144,192):
            base = compress(dense,width)
            for bits,limit in ((4,0),(5,0),(6,0),(7,0),(8,0),(8,1),(8,2),(8,3)):
                m = copy.deepcopy(base)
                mapping,counts = digits.table(bits,True,limit)
                size = adds = 0
                for name,p in m.named_parameters():
                    if '.ff.' not in name or p.ndim!=2:
                        continue
                    q,scale = digits.quant(p,bits,mapping)
                    p.copy_(q*scale)
                    size += p.numel()
                    adds += int((counts[q.abs()].sum(1)-1).clamp_min(0).sum())
                assert size==width*864
                for domain,bs in tests.items():
                    out.writerow([width,bits,limit,size,adds,domain,*measure(dense,m,bs)])
                f.flush()


if __name__=='__main__':
    main()
