"""Train an untied next-token head, then compare fixed and refitted bank layouts."""
import csv
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage112'))
from bank_transfer import T,trial,quant,domains,assign,documents,errors


def fit(h,y,seed):
    rng = T.Generator().manual_seed(seed)
    w = T.nn.Parameter(T.randn(2048,96,generator=rng)*0.01)
    opt = T.optim.AdamW([w],lr=0.01)
    for _ in range(10):
        for i in T.randperm(len(y),generator=rng).split(512):
            loss = T.nn.functional.cross_entropy(h[i]@w.T,y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return w.detach()


def coarse(h,w,bits=6):
    b,s = quant(w,bits)
    return (quant(h,bits)[0]@b.T)*s.T


def placement(h,w):
    graph = np.zeros((2048,2048),dtype=np.int64)
    for x in h.split(1024):
        ids = coarse(x,w).topk(16).indices[:,:6].numpy()
        np.add.at(graph,(ids[:,:,None],ids[:,None,:]),1)
    np.fill_diagonal(graph,0)
    return assign(graph)


def setup():
    m = trial.make('A',34101,'eager').eval()
    @T.no_grad()
    def hidden(x):
        h = m.emb(x)
        for block in m.blocks:
            h = block(h)
        return m.norm(h).flatten(0,1)
    pairs = [(hidden(x),y.flatten()) for bs in domains().values() for x,y in bs]
    h,y = [T.cat(c) for c in zip(*pairs)]
    orig = m.emb.weight.detach()
    fixed = placement(h,orig)
    test = [(key,hidden(x),x) for key,x in documents() if not key.startswith('uniform')]
    for seed in (0,116,117,118):
        w = fit(h,y,seed) if seed else orig
        yield seed,w,{'stripe':T.arange(2048),'fixed':fixed,
                      'refit':placement(h,w) if seed else fixed},test


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input layout depth tokens missing errors members targets correct loss'.split())
        for seed,w,layouts,test in setup():
            seen = set()
            for key,h,x in test:
                dense = h@w.T
                ref = dense.topk(5).indices
                seen.update(ref.unique().tolist())
                target = x[:,1:].flatten()
                logits = dense.view(*x.shape,-1)[:,:-1].reshape(-1,2048)
                metrics = [len(seen),len(target),int((logits.argmax(1)==target).sum()),
                           float(T.nn.functional.cross_entropy(logits,target,reduction='sum'))]
                scores = coarse(h,w)
                ref = ref.sort().values
                def record(name,d,ids):
                    out.writerow([seed,key,name,d,len(h),*errors(h,w,ref,ids),*metrics])
                record('global',0,scores.topk(8).indices)
                for name,p in layouts.items():
                    v,j = scores[:,p].reshape(len(h),128,16).topk(3,dim=1)
                    j = p[j*16+T.arange(16)]
                    for d in (1,2,3):
                        record(name,d,j[:,:d].flatten(1).gather(1,v[:,:d].flatten(1).topk(8).indices))
            f.flush()


if __name__=='__main__':
    main()
