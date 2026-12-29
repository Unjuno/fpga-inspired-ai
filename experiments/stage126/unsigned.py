"""Unsigned positive-only bank scores."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage124'))
from predict import T,setup,quant,ordered,data


def main():
    test = list(data())
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input bits shift tokens nonpositive5 positive_clip nonpositive8 missing errors'.split())
        for seed,w,layouts,_ in setup():
            if not seed:
                continue
            p = layouts['refit']
            b,s = quant(w,8)
            scale = (4095*s.T/s.max()).round().long()
            for key,h in test:
                dense = h@w.T
                vals,idx = dense.topk(6)
                ref = idx[:,:5].sort().values
                ties = vals[:,4]==vals[:,5]
                if ties.any():
                    ref[ties] = ordered(dense[ties])
                prod = (quant(h,8)[0]@b.T).long()*scale
                for bits,r in ((10,17),(11,16),(12,15),(12,14),(13,14),(14,13),(16,11)):
                    raw = (prod+(1<<(r-1)))>>r
                    pos = int((raw.amax(1)>=(1<<bits)).sum())
                    packed = (raw[:,p].clamp(0,(1<<bits)-1)<<11)+(2047-p)
                    top = packed.view(len(h),128,16).topk(2,dim=1).values.flatten(1).topk(8).values
                    ids = (2047-(top&2047)).sort().values
                    missing = ~(ref[:,:,None]==ids[:,None,:]).any(-1).all(-1)
                    dots = T.bmm(w[ids],h.unsqueeze(-1)).squeeze(-1)
                    sel = ids.gather(1,ordered(dots)).sort().values
                    out.writerow([seed,key,bits,r,len(h),int((vals[:,4]<=0).sum()),pos,
                                  int((top[:,7]>>11==0).sum()),int(missing.sum()),int((sel!=ref).any(-1).sum())])
            f.flush()


if __name__=='__main__':
    main()
