"""Replay the combined schedule at dataset scale with exact integer checks."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
from projection import T,features,targets,read,banks,quantize,inputs,packed,score
from gates import datasets
from split import unique


def main(method):
    h,y,test = features()
    ids,mask = targets(y)
    c,index = read(117,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    _,a,b = next(r for r in banks(117,h) if r[0]==method)
    qa,sa = quantize(a)
    qb,sb = quantize(b)
    mult = round(float(sa*sb/(s.max()*512/1023))*65536)
    with (ROOT/f'rows_{method}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for dataset,x,t in datasets(test):
            parts = []
            for batch,target in zip(x.split(512),t.split(512)):
                _,_,v,_ = inputs(batch,q,s)
                z = score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
                original = z.argmax(1)
                gap = z[:,ids]-z[:,~mask].amax(1,keepdim=True)
                act = (batch/(batch.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
                proj = (act@qb.T).long()*mult
                upper = T.maximum(proj*qa.amax(0),proj*qa.amin(0))
                limit = -upper.flip(1).cumsum(1).flip(1)
                partial = gap.long()<<16
                active = T.ones_like(partial,dtype=T.bool)
                cycles = T.full_like(target,3336+3*434)
                for j in range(12):
                    cycles += active.sum(1)
                    active &= (partial>>29)>=(limit[:,j,None]>>29)
                    partial += proj[:,j,None]*qa[:,j]
                assert not ((partial>=0)&~active).any()
                final = z.long()<<16
                final[:,ids] += proj@qa.long().T
                pred = final.argmax(1)
                final[:,ids] = final[:,ids].masked_fill(~active,-2**60)
                assert T.equal(pred,final.argmax(1))
                parts.append(T.stack([cycles,(original==target).long(),(pred==target).long(),
                                      (pred!=original).long(),((pred==target)&mask[target]).long()],1))
            rows = T.cat(parts)
            for i in range(4600,9900,100):
                group = rows[(rows[:,0]>=i)&(rows[:,0]<i+100)]
                out.writerow([method,dataset,i,len(group),*group.sum(0).tolist()])
            assert rows[:,0].min()>=4600 and rows[:,0].max()<9900
            f.flush()


if __name__=='__main__':
    main(sys.argv[1])
