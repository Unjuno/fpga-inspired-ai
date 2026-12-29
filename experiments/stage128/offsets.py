"""Stress the 11-bit key with a common integer translation."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage124'))
from predict import T,setup,quant,ordered,data


def batches():
    test = list(data())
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
            score = ((prod[:,p]+32768)>>16).int()
            yield seed,key,h,w,ref,p.int(),score


def evaluate(h,w,ref,p,score,maximum=2047):
    packed = (score.clamp(0,maximum)<<11)+(2047-p)
    top = packed.view(len(h),128,16).topk(2,dim=1).values.flatten(1).topk(8).values
    ids = (2047-(top&2047)).long().sort().values
    missing = ~(ref[:,:,None]==ids[:,None,:]).any(-1).all(-1)
    dots = T.bmm(w[ids],h.unsqueeze(-1)).squeeze(-1)
    sel = ids.gather(1,ordered(dots)).sort().values
    return [len(h),int((top[:,7]>>11==0).sum()),int((top[:,7]>>11==maximum).sum()),
            int(missing.sum()),int((sel!=ref).any(-1).sum())]


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input offset tokens floor ceiling missing errors'.split())
        for seed,key,h,w,ref,p,score in batches():
            for offset in (-2048,-1024,-512,-256,-128,-64,0,512,1024,1536,1792,2048):
                out.writerow([seed,key,offset,*evaluate(h,w,ref,p,score+offset)])
            f.flush()


if __name__=='__main__':
    main()
