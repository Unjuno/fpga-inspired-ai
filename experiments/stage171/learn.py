"""Train the center selection itself, then export hard four-bit indices."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage170'))
from direct import T,features,fit,report,restore,assignments,init


def train_routes(h,y,seed,warm,*,reserve=False):
    c,rng = init(seed)
    ids = assignments(seed,'balanced')
    logits = T.nn.Parameter(T.nn.functional.one_hot(ids,16).float()*0.1)
    opt = T.optim.AdamW([{'params':[c],'lr':0.01},{'params':[logits],'lr':0.03}])
    if reserve:
        tokens = T.arange(2048)
        fixed = T.stack([tokens & 15,(tokens>>4)&15,(tokens>>8)&7])
    for epoch in range(10):
        for ix in T.randperm(len(y),generator=rng).split(512):
            if epoch<8:
                soft = ((logits/0.5).softmax(-1)@c).transpose(0,1).reshape(2048,96)
                if epoch<warm:
                    matrix = soft
                else:
                    # Hard forward, soft surrogate gradient for centers and routing.
                    hard = restore(c.detach(),logits.detach().argmax(-1))
                    matrix = hard+(soft-soft.detach())
            else:
                if logits.requires_grad:
                    logits.requires_grad_(False)
                    ids = logits.detach().argmax(-1)
                matrix = restore(c,ids)
            if reserve:
                tail = c[-3:].gather(1,fixed[:,:,None].expand(-1,-1,4))
                matrix = T.cat([matrix[:,:84],tail.transpose(0,1).reshape(2048,12)],1)
            loss = T.nn.functional.cross_entropy(h[ix]@matrix.T,y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    if reserve:
        ids[-3:] = fixed
        assert len(ids.T.unique(dim=0))==2048
    return c.detach(),ids


def main():
    h,y,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed k method input tokens correct flips nll kl'.split())
        for seed in (116,117,118):
            w = fit(h,y,seed)
            for warm in (0,4):
                c,ids = train_routes(h,y,seed,warm)
                T.save((c,ids),ROOT/f'head_{seed}_{warm}.pt')
                report(out,seed,16,f'warm{warm}',test,w,restore(c,ids))
                f.flush()


if __name__=='__main__':
    main()
