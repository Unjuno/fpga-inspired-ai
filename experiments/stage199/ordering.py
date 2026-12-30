"""Compare dynamic range ordering with static order on fixed integer samples."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage198'))
from early import T,features,targets,read,banks,quantize,inputs,packed,unique,score,screen


def main():
    h,y,test = features()
    ids,mask = targets(y)
    x = T.cat([doc[1][:64] for doc in test])
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed method mode order step tokens macs live changed'.split())
        for seed in (116,117,118):
            c,index = read(seed,128,4,188)
            _,q,s = packed(c,index)
            codes,inv,*_ = unique(index[:21])
            for method,a,b in banks(seed,h):
                qa,sa = quantize(a)
                qb,sb = quantize(b)
                multiplier = round(float(sa*sb/(s.max()*512/1023))*65536)
                for mode,batch in [('text',x),('negated',-x),('tie',T.zeros_like(x[:1]))]:
                    _,_,v,_ = inputs(batch,q,s)
                    z = score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
                    base = z.long()*65536
                    act = (batch/(batch.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
                    proj = (act@qb.T).long()*multiplier
                    upper = T.maximum(proj*qa.amax(0),proj*qa.amin(0))
                    terms = proj[:,None,:]*qa[None,:,:]
                    width = proj.abs()*(qa.amax(0)-qa.amin(0))
                    orders = {'natural':T.arange(12).expand(len(batch),12),
                              'wide':width.argsort(1,descending=True),'narrow':width.argsort(1)}
                    ref = None
                    for name,perm in orders.items():
                        ordered = terms.gather(2,perm[:,None,:].expand_as(terms))
                        for step in (1,3):
                            macs,live,changed,pred = screen(base,ids,ordered,upper.gather(1,perm),step)
                            if ref is None:
                                ref = pred
                            assert T.equal(ref,pred)
                            out.writerow([seed,method,mode,name,step,len(batch),macs,live,changed])
                f.flush()


if __name__=='__main__':
    main()
