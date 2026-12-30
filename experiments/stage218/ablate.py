"""Measure overlap between learned correction and online tagged predictions."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
for n in (210,215):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from codes import T,features,targets,read,banks,quantize,inputs,packed,score,datasets,unique,compress
from history import trace


def main(seed):
    h,y,test = features()
    ids,mask = targets(y)
    order = ids.argsort()
    ids = ids[order]
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    _,a,b = next(r for r in banks(seed,h) if r[0]=='direct')
    qa,sa = quantize(a)
    qb,sb = quantize(b)
    matrix = compress(qa,'lut4')[0][order].T.long().contiguous()
    mult = round(float(sa*sb/(s.max()*512/1023))*65536)
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for dataset,x,t in datasets(test):
            base,corrected = [],[]
            for batch in x.split(512):
                _,_,v,_ = inputs(batch,q,s)
                z = score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
                base.append(z.argmax(1))
                act = (batch/(batch.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
                full = z.long()<<16
                full[:,ids] += ((act@qb.T).long()*mult)@matrix
                corrected.append(full.argmax(1))
            original = T.cat(base)
            alt,sure = trace(t,2,256)
            previous = t.view(-1,95).roll(1,1).flatten()
            for mode,w in [('base',original),('direct',T.cat(corrected))]:
                for rule,match,candidate in [('none',T.zeros_like(sure),alt),('repeat',alt>=0,previous),
                                             ('confirm',sure,alt),('cache',alt>=0,alt)]:
                    final = T.where(match,candidate,w)
                    hit = final==t
                    out.writerow([seed,dataset,mode,rule,len(t),int((original==t).sum()),int(hit.sum()),
                                  int((hit & mask[t]).sum()),int(((w==t)&~hit).sum()),
                                  int((hit&(w!=t)).sum())])
            f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
