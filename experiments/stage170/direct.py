"""Fit a shared head directly to next-token labels with fixed assignments."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage153'))
from codebook import T,features,fit,restore,report


def assignments(seed,mode):
    rng = T.Generator().manual_seed(seed+17000)
    if mode=='random':
        return T.randint(16,(24,2048),generator=rng)
    if mode=='balanced':
        return T.stack([T.randperm(2048,generator=rng)%16 for _ in range(24)])
    if mode=='rotate':
        x = T.arange(2048)
        return T.stack([((x|(x<<11))>>(g%11))&15 for g in range(24)])
    raise ValueError(mode)


def init(seed):
    # Match the dense head's batch order by consuming the same initial draws.
    rng = T.Generator().manual_seed(seed)
    w = T.randn(2048,96,generator=rng)*0.01
    return T.nn.Parameter(w[:16].view(16,24,4).transpose(0,1).contiguous()),rng


def train(h,y,seed,ids):
    centers,rng = init(seed)
    opt = T.optim.AdamW([centers],lr=0.01)
    for _ in range(10):
        for ix in T.randperm(len(y),generator=rng).split(512):
            logits = h[ix]@restore(centers,ids).T
            loss = T.nn.functional.cross_entropy(logits,y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return centers.detach()


def main():
    h,y,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed k method input tokens correct flips nll kl'.split())
        for seed in (116,117,118):
            w = fit(h,y,seed)
            report(out,seed,0,'dense',test,w,w)
            for mode in ('random','balanced','rotate'):
                ids = assignments(seed,mode)
                c = train(h,y,seed,ids)
                report(out,seed,16,mode,test,w,restore(c,ids))
                f.flush()


if __name__=='__main__':
    main()
