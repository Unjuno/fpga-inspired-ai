"""Bound remaining low-rank products using per-column extrema."""
import sys
from pathlib import Path
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage196'))
from gates import T,features,targets,read,restore,banks,datasets
from budget_integer import inputs,packed,unique,score


def quantize(v):
    scale = v.abs().max()/127
    return (v/scale).round().int(),scale


def screen(base,ids,terms,upper,step):
    pred = base.argmax(1)
    outside = base.clone()
    outside[:,ids] = -2**60
    best = outside.amax(1)
    partial = base[:,ids].clone()
    remain = upper.sum(1)
    live = T.ones_like(partial,dtype=T.bool)
    macs = 0
    for start in range(0,12,step):
        live &= partial+remain[:,None]>=best[:,None]
        macs += int(live.sum())*step
        partial += terms[:,:,start:start+step].sum(2)
        remain -= upper[:,start:start+step].sum(1)
    # Only unmodified scores are safe incumbents on arbitrary inputs.
    full = base.clone()
    full[:,ids] = partial
    full_best,full_pred = full.max(1)
    full[:,ids] = partial.masked_fill(~live,-2**60)
    val,idx = full.max(1)
    assert T.equal(val,full_best) and T.equal(idx,full_pred)
    return macs,int(live.sum()),int((idx!=pred).sum()),idx


def main(seed):
    h,y,test = features()
    ids,mask = targets(y)
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    models = list(banks(seed,h))
    with (ROOT/f'rows{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for label,x,t in datasets(test):
            for method,a,b in models:
                qa,sa = quantize(a)
                qb,sb = quantize(b)
                # Align in units of 1/65536 of a base score.
                multiplier = round(float(sa*sb/(s.max()*512/1023))*65536)
                assert multiplier>0
                totals = {}
                for batch,target in zip(x.split(512),t.split(512)):
                    _,_,v,_ = inputs(batch,q,s)
                    z = score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
                    assert not mask[z.argmax(1)].any()
                    base = z.long()*65536
                    act = (batch/(batch.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
                    proj = (act@qb.T).long()*multiplier
                    upper = T.maximum(proj*qa.amax(0),proj*qa.amin(0))
                    terms = proj[:,None,:]*qa[None,:,:]
                    for order in ('natural','energy'):
                        perm = T.arange(12) if order=='natural' else (a.norm(dim=0)*b.norm(dim=1)).argsort(descending=True)
                        ordered = terms[:,:,perm]
                        for step in (1,3,6,12):
                            macs,live,flips,pred = screen(base,ids,ordered,upper[:,perm],step)
                            hits = int(((pred==target)&mask[target]).sum())
                            values = [macs,live,flips,hits,int((pred==target).sum())]
                            old = totals.get((order,step),[0]*5)
                            totals[order,step] = [u+v for u,v in zip(old,values)]
                for key,vals in totals.items():
                    out.writerow([seed,method,label,*key,multiplier,len(t),*vals])
                f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
