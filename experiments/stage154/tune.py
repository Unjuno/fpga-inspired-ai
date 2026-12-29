"""Hold group wiring fixed while fine-tuning shared weight vectors."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage153'))
from codebook import T,features,fit,cluster,restore,report


def tune(h,w,c,ids,*,return_centers=False):
    centers = T.nn.Parameter(c.clone())
    opt = T.optim.Adam([centers],lr=0.002)
    rng = T.Generator().manual_seed(154)
    for epoch in range(1,5):
        for ix in T.randperm(len(h),generator=rng).split(512):
            x = h[ix]
            target = (x@w.T).softmax(1)
            logits = x@restore(centers,ids).T
            loss = T.nn.functional.cross_entropy(logits,target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch in (1,4):
            yield epoch,centers.detach().clone() if return_centers else restore(centers.detach(),ids)


def main():
    h,y,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed k epoch input tokens correct flips nll kl'.split())
        for seed in (116,117,118):
            w = fit(h,y,seed)
            for k in (16,64,256):
                c,ids = cluster(h,w,k,'activation')
                for epoch,approx in tune(h,w,c,ids):
                    report(out,seed,k,epoch,test,w,approx)
                    f.flush()


if __name__=='__main__':
    main()
