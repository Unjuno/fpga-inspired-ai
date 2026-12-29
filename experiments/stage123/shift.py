"""Trade fixed shift headroom against saturation and a two-pass adaptive shift."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage121'))
from keys import T,setup,quant,ordered


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input shift tokens clipped tied errors'.split())
        for seed,w,layouts,test in setup():
            if not seed:
                continue
            p = layouts['refit']
            b,s = quant(w,8)
            scale = (4095*s.T/s.max()).round().long()
            for key,h,_ in test:
                dense = h@w.T
                vals,idx = dense.topk(6)
                ref = idx[:,:5].sort().values
                ties = vals[:,4]==vals[:,5]
                if ties.any():
                    ref[ties] = ordered(dense[ties])
                prod = (quant(h,8)[0]@b.T).long()*scale
                # Smallest shift with rounded absolute peak <= 2047.
                peak = prod.abs().amax(1,keepdim=True)
                adaptive = T.ones_like(peak)
                for n in range(1,22):
                    adaptive += ((peak+(1<<(n-1)))>>n)>2047
                for shift in (22,18,16,14,12,10,0):
                    r = shift or adaptive
                    raw = (prod+(1<<(r-1)))>>r
                    clipped = ((raw>2047)|(raw< -2048)).any(1)
                    if not shift:
                        assert not clipped.any()
                    packed = (raw[:,p].clamp(-2048,2047)<<11)+(2047-p)
                    top = packed.view(len(h),128,16).topk(2,dim=1).values.flatten(1).topk(9).values
                    ids = (2047-(top[:,:8]&2047)).sort().values
                    dots = T.bmm(w[ids],h.unsqueeze(-1)).squeeze(-1)
                    sel = ids.gather(1,ordered(dots)).sort().values
                    err = (sel!=ref).any(-1)
                    tied = (top[:,7]>>11)==(top[:,8]>>11)
                    out.writerow([seed,key,shift,len(h),int(clipped.sum()),int(tied.sum()),int(err.sum())])
            f.flush()


if __name__=='__main__':
    main()
