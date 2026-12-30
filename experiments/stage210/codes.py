"""Compress only the residual output coefficients, preserving projection alignment."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
from projection import T,features,targets,read,banks,quantize,inputs,packed,score
from gates import datasets
from split import unique


def compress(a,policy):
    if policy=='byte':
        return a,T.arange(-128,128,dtype=T.int),a+128
    bits = int(policy[-1])
    n = 1<<bits
    if policy.startswith('shift'):
        lut = T.arange(-n//2,n//2,dtype=T.int)*(256//n)
        codes = (a.float()/(256//n)).round().int().clamp(-n//2,n//2-1)+n//2
    else:
        values = a.flatten().float()
        centers = T.quantile(values,T.linspace(0,1,n))
        for _ in range(24):
            idx = (values[:,None]-centers).abs().argmin(1)
            centers = T.stack([values[idx==i].mean() if (idx==i).any() else c for i,c in enumerate(centers)])
        lut = centers.round().int().sort().values
        codes = (a[:,:,None]-lut).abs().argmin(2)
    return lut[codes.long()],lut,codes


def evaluate(seed,root,adjust=None):
    h,y,test = features()
    ids,mask = targets(y)
    order = ids.argsort()
    ids = ids[order]
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    models = []
    for method,a,b in banks(seed,h):
        qa,sa = quantize(a)
        qb,sb = quantize(b)
        mult = round(float(sa*sb/(s.max()*512/1023))*65536)
        variants = {}
        policies = ['byte','lut4','lut2'] if adjust else ['byte','shift4','lut4','shift3','lut3','shift2','lut2']
        for policy in policies:
            if adjust and policy!='byte':
                restored,_,_,metric = adjust(qa,qb,h,policy)
            else:
                restored,lut,_ = compress(qa,policy)
                metric = 0. if adjust else len(lut).bit_length()-1
            variants[policy] = (restored[order].T.long().contiguous(),metric)
        models.append((method,qb,mult,variants))
    with (root/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for dataset,x,t in datasets(test):
            stats = {}
            for batch,target in zip(x.split(512),t.split(512)):
                _,_,v,_ = inputs(batch,q,s)
                z = score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
                best,pred = z.max(1)
                assert not mask[pred].any()
                gap = (z[:,ids]-best[:,None]).long()<<16
                act = (batch/(batch.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
                for method,qb,mult,variants in models:
                    proj = (act@qb.T).long()*mult
                    for policy,(matrix,metric) in variants.items():
                        delta = proj@matrix
                        value,i = (gap+delta).max(1)
                        alt = ids[i]
                        take = (value>0)|((value==0)&(alt<pred))
                        winner = T.where(take,alt,pred)
                        if policy=='byte':
                            reference = winner
                        vals = [len(batch),int((pred==target).sum()),int(take.sum()),
                                int((take&(alt==target)).sum()),int((take&(pred==target)).sum()),
                                int((winner==target).sum()),int((winner!=reference).sum())]
                        key = method,policy,metric
                        stats[key] = [u+v for u,v in zip(stats.get(key,[0]*len(vals)),vals)]
            for key,vals in stats.items():
                out.writerow([seed,dataset,*key,*vals])
            f.flush()


if __name__=='__main__':
    evaluate(int(sys.argv[1]),ROOT)
