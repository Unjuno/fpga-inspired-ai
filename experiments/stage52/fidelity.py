"""Teacher KL and top-one disagreement after local FFN repair."""
from pathlib import Path
import sys
import csv
import copy
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage49'))
from transfer import documents, compact, trial, T


@T.no_grad()
def measure(teacher,student,bs):
    total = flips = 0
    kl = loss = 0.
    for x,y in bs:
        a = teacher(x).log_softmax(-1)
        b = student(x).log_softmax(-1)
        kl += float((a.exp()*(a-b)).sum(dtype=T.float64))
        flips += int((a.argmax(-1)!=b.argmax(-1)).sum())
        loss += float((a-b).gather(-1,y.unsqueeze(-1)).sum(dtype=T.float64))
        total += y.numel()
    return total,kl/total,flips/total,loss/total


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    tests = {'archive':T.load(trial.R/'test.pt',weights_only=True)}
    for _,kind,batches in documents():
        tests.setdefault(kind,[]).extend(batches)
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
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('width repair domain tokens kl flips delta_nll'.split())
        for width in (16,32,48,64,80,96,128,144,192):
            for repair in (False,True):
                m = copy.deepcopy(dense)
                for i,p in enumerate(layers):
                    z = T.cat(samples[p])
                    score = z.square().mean(0).view(-1,8).sum(1)
                    keep = T.ones(24,dtype=T.bool)
                    keep[score.topk(24-width//8,largest=False).indices]=False
                    idx = T.where(keep.repeat_interleave(8))[0]
                    ff = compact.Narrow(dense.blocks[i].ff,idx)
                    if repair and width<192:
                        a = z[:,idx].double()
                        residual = p(z).double()-a@ff.down.weight.double().T
                        gram = a.T@a
                        gram.diagonal().add_(.001*gram.diag().mean())
                        ff.down.weight.add_(T.linalg.solve(gram,a.T@residual).T.float())
                    m.blocks[i].ff = ff
                for domain,bs in tests.items():
                    vals = measure(dense,m,bs)
                    assert width<192 or vals[1:]==(0.,0.,0.)
                    out.writerow([width,int(repair),domain,*vals])


if __name__=='__main__':
    main()
