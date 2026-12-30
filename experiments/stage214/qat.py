"""Fine-tune the direct bank with fixed integer LUT levels and a straight-through gradient."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage210'))
from codes import T,features,targets,read,banks,quantize,inputs,packed,score,datasets,unique,compress


def act(x):
    return (x/(x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()


def tune(qa,lut,base,other,projection,label,seed,aware):
    shadow = T.nn.Parameter(qa.float())
    rng = T.Generator().manual_seed(seed+21400)
    opt = T.optim.Adam([shadow],lr=.15)
    def nearest():
        return lut[(shadow.detach()[:,:,None]-lut).abs().argmin(2)]
    for _ in range(3):
        for ix in T.randperm(len(label),generator=rng).split(512):
            w = shadow+(nearest()-shadow.detach()) if aware else shadow
            logits = T.cat([base[ix]+projection[ix]@w.T,other[ix]],1)
            loss = T.nn.functional.cross_entropy(logits,label[ix],reduction='none')
            weights = 1.+3*(label[ix]!=len(qa)).float()
            opt.zero_grad(set_to_none=True)
            ((weights*loss).sum()/weights.sum()).backward()
            opt.step()
    return nearest()


def main(seed):
    h,y,test = features()
    ids,mask = targets(y)
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    def logits(x):
        _,_,v,scale = inputs(x,q,s)
        return score(v[:21],codes)[:,inv]+score(v[21:],index[21:]),scale
    _,a,b = next(r for r in banks(seed,h) if r[0]=='direct')
    qa,sa = quantize(a)
    qb,sb = quantize(b)
    mult = round(float(sa*sb/(s.max()*512/1023))*65536)
    parts = []
    for x in h.split(512):
        z,scale = logits(x)
        parts.append((z[:,ids]*scale,(z[:,~mask]*scale).logsumexp(1,keepdim=True),
                      (act(x)@qb.T).float()*scale*(mult/65536)))
    base,other,projection = [T.cat(col) for col in zip(*parts)]
    labels = T.full((2048,),len(ids))
    labels[ids] = T.arange(len(ids))
    models = {}
    order = ids.argsort()
    for bits in (2,4):
        w,lut,_ = compress(qa,f'lut{bits}')
        models[bits,'frozen'] = w
        for mode in ('post','aware'):
            models[bits,mode] = tune(qa,lut,base,other,projection,labels[y],seed,mode=='aware')
    ids = ids[order]
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for dataset,x,t in datasets(test):
            stats = {}
            for batch,target in zip(x.split(512),t.split(512)):
                z,_ = logits(batch)
                best,pred = z.max(1)
                assert not mask[pred].any()
                gap = (z[:,ids]-best[:,None]).long()<<16
                proj = (act(batch)@qb.T).long()*mult
                for key,matrix in models.items():
                    value,j = (gap+proj@matrix[order].long().T.contiguous()).max(1)
                    alt = ids[j]
                    take = (value>0)|((value==0)&(alt<pred))
                    vals = [len(batch),int((pred==target).sum()),int(take.sum()),
                            int((take&(alt==target)).sum()),int((take&(pred==target)).sum()),
                            int((T.where(take,alt,pred)==target).sum())]
                    stats[key] = [u+v for u,v in zip(stats.get(key,[0]*6),vals)]
            for key,vals in stats.items():
                out.writerow([seed,dataset,*key,*vals])
            f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
