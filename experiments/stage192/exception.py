"""Freeze the hot dictionary and train residuals only for observed shared IDs."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage189'))
from budget_integer import T,features,examples,read,restore


def targets(y):
    counts = y.bincount(minlength=2048)
    ids = counts.argsort(descending=True,stable=True)[127:int((counts>0).sum())]
    mask = T.zeros(2048,dtype=T.bool)
    mask[ids] = True
    return ids,mask


def train(h,y,w,ids,mask,seed,factor,rank=None):
    if rank is None:
        delta = T.nn.Parameter(T.zeros(len(ids),96))
        params = [delta]
    else:
        init = T.Generator().manual_seed(seed+19500)
        a = T.nn.Parameter(T.zeros(len(ids),rank))
        b = T.nn.Parameter(T.randn(rank,96,generator=init)*.05)
        params = [a,b]
    opt = T.optim.AdamW(params,lr=.01)
    rng = T.Generator().manual_seed(seed+19200)
    weight = 1.+(factor-1)*mask.float()
    # Collapse all unchanged classes into one log-sum-exp competitor.
    base = h@w[ids].T
    other = T.cat([(batch@w[~mask].T).logsumexp(1,keepdim=True) for batch in h.split(512)])
    labels = T.full((2048,),len(ids))
    labels[ids] = T.arange(len(ids))
    for _ in range(10):
        for i in T.randperm(len(y),generator=rng).split(512):
            correction = h[i]@delta.T if rank is None else (h[i]@b.T)@a.T
            z = T.cat([base[i]+correction,other[i]],1)
            loss = T.nn.functional.cross_entropy(z,labels[y[i]],reduction='none')
            weights = weight[y[i]]
            opt.zero_grad(set_to_none=True)
            ((loss*weights).sum()/weights.sum()).backward()
            opt.step()
    return delta.detach() if rank is None else (a.detach(),b.detach())


def evaluate(out,fields,rows,w,mask):
    for dataset,docs in rows:
        for key,x,y in docs:
            z = x@w.T
            pred = z.argmax(1)
            hit = pred==y
            out.writerow([*fields,dataset,key,len(y),int(hit.sum()),int(mask[y].sum()),
                          int(mask[pred].sum()),int((hit & mask[y]).sum()),
                          float(T.nn.functional.cross_entropy(z,y,reduction='sum'))])


def main(seed):
    h,y,test = features()
    rows = [('stage124',test),('stage112',list(examples()))]
    ids,mask = targets(y)
    w = restore(*read(seed,128,4,188))
    with (ROOT/f'rows{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        evaluate(out,[seed,0],rows,w,mask)
        for factor in (1,4,16,64):
            delta = train(h,y,w,ids,mask,seed,factor)
            (ROOT/f'{seed}_{factor}.bin').write_bytes(delta.numpy().astype('<f4').tobytes())
            model = w.clone()
            model[ids] += delta
            evaluate(out,[seed,factor],rows,model,mask)
            f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
