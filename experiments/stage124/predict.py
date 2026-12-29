"""Frozen transfer and one-bit shift predictors."""
from pathlib import Path
import sys
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage121'))
from keys import T,setup,quant,ordered
from readout import trial


@T.no_grad()
def data():
    m = trial.make('A',34101,'eager').eval()
    with np.load(ROOT/'tokens.npz',allow_pickle=False) as archive:
        for key in archive.files:
            h = m.emb(T.tensor(archive[key],dtype=T.long))
            for block in m.blocks:
                h = block(h)
            yield key,m.norm(h).flatten(0,1)


def shifts(prod,p):
    peak = prod.abs().amax(1,keepdim=True)
    adaptive = T.ones_like(peak)
    for n in range(1,22):
        adaptive += ((peak+(1<<(n-1)))>>n)>2047
    # Round toward +infinity at half. Positive overflow begins at 2047.5.
    limit = (2048<<16)-(1<<15)
    high = prod.amax(1,keepdim=True)>=limit
    prev = high.view(-1,96).roll(1,1)
    prev[:,0] = True
    prefix = prod[:,p[:16]].amax(1,keepdim=True)>=limit
    return {'fix16':16,'fix18':18,'adaptive':adaptive,'positive':16+2*high,
            'previous':16+2*prev.flatten()[:,None],'prefix':16+2*prefix}


def main():
    test = list(data())
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input mode tokens wide positive_clip negative_clip missing errors'.split())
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
                for mode,r in shifts(prod,p).items():
                    raw = (prod+(1<<(r-1)))>>r
                    pos = int((raw.amax(1)>2047).sum())
                    neg = int((raw.amin(1)<-2048).sum())
                    packed = (raw[:,p].clamp(-2048,2047)<<11)+(2047-p)
                    top = packed.view(len(h),128,16).topk(2,dim=1).values.flatten(1).topk(8).values
                    ids = (2047-(top&2047)).sort().values
                    missing = ~(ref[:,:,None]==ids[:,None,:]).any(-1).all(-1)
                    dots = T.bmm(w[ids],h.unsqueeze(-1)).squeeze(-1)
                    sel = ids.gather(1,ordered(dots)).sort().values
                    wide = int((T.as_tensor(r).expand(len(h),1)>16).sum())
                    out.writerow([seed,key,mode,len(h),wide,pos,neg,int(missing.sum()),int((sel!=ref).any(-1).sum())])
            f.flush()


if __name__=='__main__':
    main()
