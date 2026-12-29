"""Reuse four-input dot products by clustering trained vocabulary weights."""
import csv
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage124'))
from predict import T,trial,data
from readout import fit,domains


@T.no_grad()
def features():
    m = trial.make('A',34101,'eager').eval()
    train = []
    for batches in domains().values():
        for x,y in batches:
            h = m.emb(x)
            for block in m.blocks:
                h = block(h)
            train.append((m.norm(h).flatten(0,1),y.flatten()))
    with np.load(ROOT.parent/'stage124/tokens.npz',allow_pickle=False) as archive:
        test = [(key,h.view(-1,96,96)[:,:-1].reshape(-1,96),
                 T.tensor(archive[key],dtype=T.long)[:,1:].flatten()) for key,h in data()]
    return *[T.cat(v) for v in zip(*train)],test


def cluster(h,w,k,metric):
    x = w.reshape(-1,24,4).transpose(0,1).contiguous()
    a = h.reshape(-1,24,4).transpose(0,1)
    gram = (a.transpose(1,2)@a)/len(h)
    transform = T.linalg.cholesky(gram+1e-5*T.eye(4)) if metric=='activation' else T.eye(4)
    rng = T.Generator().manual_seed(153)
    centers = x[:,T.randperm(len(w),generator=rng)[:k]].clone()
    features = x@transform
    for _ in range(12):
        ids = T.cdist(features,centers@transform).argmin(2)
        counts = T.zeros(24,k).scatter_add_(1,ids,T.ones_like(ids,dtype=T.float))
        sums = T.zeros_like(centers).scatter_add_(1,ids.unsqueeze(2).expand_as(x),x)
        centers = T.where(counts.unsqueeze(2)>0,sums/counts.clamp_min(1).unsqueeze(2),centers)
    return centers,ids


def restore(c,ids):
    return c.gather(1,ids.unsqueeze(2).expand(-1,-1,4)).transpose(0,1).reshape(-1,96)


def lookup(h,c,ids):
    products = h.view(-1,24,4).transpose(0,1)@c.transpose(1,2)
    return products.gather(2,ids[:,None,:].expand(-1,len(h),-1)).sum(0)


def report(out,seed,k,metric,test,w,approx):
    for key,h,y in test:
        ref = (h@w.T).log_softmax(1)
        est = (h@approx.T).log_softmax(1)
        choice = est.argmax(1)
        nll = -est.gather(1,y[:,None]).double().sum()
        kl = (ref.exp()*(ref-est)).double().sum()
        out.writerow([seed,k,metric,key,len(y),int((choice==y).sum()),int((choice!=ref.argmax(1)).sum()),
                      float(nll),float(kl)])


def main():
    h,y,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed k metric input tokens correct flips nll kl'.split())
        for seed in (116,117,118):
            w = fit(h,y,seed)
            report(out,seed,0,'dense',test,w,w)
            for k in (16,64,256):
                for metric in ('weight','activation'):
                    c,ids = cluster(h,w,k,metric)
                    approx = restore(c,ids)
                    sample = test[0][1][:128]
                    T.testing.assert_close(lookup(sample,c,ids),sample@approx.T,atol=2e-5,rtol=1e-5)
                    report(out,seed,k,metric,test,w,approx)
                    f.flush()


if __name__=='__main__':
    main()
