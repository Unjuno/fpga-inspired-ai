"""Permit a correction only when the outside winner has low training precision."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage210'))
from codes import T,features,targets,read,banks,quantize,inputs,packed,score,datasets,unique,compress


def main(seed):
    h,y,test = features()
    ids,mask = targets(y)
    order = ids.argsort()
    ids = ids[order]
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])

    def base(x):
        _,_,v,_ = inputs(x,q,s)
        return score(v[:21],codes)[:,inv]+score(v[21:],index[21:])

    outside = (~mask).nonzero().flatten()
    pred = T.cat([outside[base(x)[:,outside].argmax(1)] for x in h.split(512)])
    count = pred.bincount(minlength=2048)
    hit = pred[pred==y].bincount(minlength=2048)
    gates = {}
    for percent in (1,2,5,10,20,100):
        allow = (count>=16)&(100*hit<=percent*count)
        if percent==100:
            allow[:] = True
        gates[percent] = allow
    models = []
    for method,a,b in banks(seed,h):
        qa,sa = quantize(a)
        qb,sb = quantize(b)
        mult = round(float(sa*sb/(s.max()*512/1023))*65536)
        matrix = compress(qa,'lut4')[0][order].T.long().contiguous()
        models.append((method,qb,mult,matrix))
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for dataset,x,t in datasets(test):
            stats = {}
            for batch,target in zip(x.split(512),t.split(512)):
                z = base(batch)
                best,pred = z.max(1)
                assert not mask[pred].any()
                gap = (z[:,ids]-best[:,None]).long()<<16
                act = (batch/(batch.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
                for method,qb,mult,matrix in models:
                    delta = ((act@qb.T).long()*mult)@matrix
                    value,i = (gap+delta).max(1)
                    alt = ids[i]
                    for percent,allow in gates.items():
                        call = allow[pred]
                        take = call & ((value>0)|((value==0)&(alt<pred)))
                        winner = T.where(take,alt,pred)
                        vals = [len(batch),int((pred==target).sum()),int(call.sum()),int(take.sum()),
                                int((take&(alt==target)).sum()),int((take&(pred==target)).sum()),
                                int((winner==target).sum())]
                        key = method,percent,int(allow.sum())
                        stats[key] = [u+v for u,v in zip(stats.get(key,[0]*len(vals)),vals)]
            for key,vals in stats.items():
                out.writerow([seed,dataset,*key,*vals])
            f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
