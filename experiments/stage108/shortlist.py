"""Coarse parallel score pass followed by gathered FP32 dot products."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage102'))
from rsqrt import T,trial
from block import domains


def quant(x,bits):
    limit = 2**(bits-1)-1
    scale = x.abs().amax(-1,keepdim=True).clamp_min(1e-12)/limit
    return (x/scale).round(),scale


@T.no_grad()
def main():
    m = trial.make('A',34101,'eager').eval()
    w = m.emb.weight
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain batch bits size tokens coarse_errors missing rerank_errors'.split())
        for domain,bs in domains().items():
            for i,(x,_) in enumerate(bs):
                h = m.emb(x)
                for b in m.blocks:
                    h = b(h)
                h = m.norm(h).flatten(0,1)
                ref = (h@w.T).topk(5).indices.sort().values
                for bits in (4,6,8):
                    a,_ = quant(h,bits)
                    b,s = quant(w,bits)
                    order = ((a@b.T)*s.T).topk(32).indices
                    coarse = int((order[:,:5].sort().values!=ref).any(-1).sum())
                    scores = T.bmm(w[order],h.unsqueeze(-1)).squeeze(-1)
                    for size in (5,6,8,12,16,32):
                        ids = order[:,:size]
                        missing = ~(ref[:,:,None]==ids[:,None,:]).any(-1).all(-1)
                        selected = ids.gather(1,scores[:,:size].topk(5).indices).sort().values
                        err = (selected!=ref).any(-1)
                        assert (err|~missing).all()
                        out.writerow([domain,i,bits,size,len(h),coarse,int(missing.sum()),int(err.sum())])


if __name__=='__main__':
    main()
