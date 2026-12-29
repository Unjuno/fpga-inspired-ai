"""Compare fixed permutations of the 96 hidden features before codebook fitting."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage153'))
from codebook import T,features,fit,cluster,restore,report


def group(x,similar=True):
    unit = T.nn.functional.normalize(x.T,dim=1)
    scores = (unit@unit.T).abs()
    remaining = set(range(96))
    result = []
    while remaining:
        anchor = min(remaining)
        remaining.remove(anchor)
        block = [anchor]
        while len(block)<4:
            total = scores[block].sum(0)
            selected = min(remaining,key=lambda j:((-1 if similar else 1)*float(total[j]),j))
            remaining.remove(selected)
            block.append(selected)
        result.extend(block)
    return T.tensor(result)


def main():
    h,y,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed k order input tokens correct flips nll kl'.split())
        for seed in (116,117,118):
            w = fit(h,y,seed)
            orders = {'random':T.randperm(96,generator=T.Generator().manual_seed(155)),
                      'similar':group(h),'dissimilar':group(h,False),'weights':group(w)}
            for name,p in orders.items():
                assert T.equal(p.sort().values,T.arange(96))
                for k in (16,64):
                    c,ids = cluster(h[:,p],w[:,p],k,'activation')
                    approx = restore(c,ids)[:,p.argsort()]
                    report(out,seed,k,name,test,w,approx)
                    f.flush()


if __name__=='__main__':
    main()
