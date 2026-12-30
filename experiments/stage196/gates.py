"""Separate the cost of invoking a bank from the cost of accepting its output."""
import sys
import csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage194'))
from factorize import T,features,examples,targets,read,restore,residual,int8,factors


def banks(seed,h,k=12):
    a,b = factors(residual(seed,4),h,'activation')
    yield 'svd',int8(a[:,:k]),int8(b[:k])
    buf = (ROOT.parent/f'stage195/{seed}_{k}.bin').read_bytes()
    flat = T.from_numpy(np.frombuffer(buf,dtype='<f4').copy())
    yield 'direct',int8(flat[:434*k].reshape(434,k)),int8(flat[434*k:].reshape(k,96))


def datasets(test):
    for label,rows in [('stage124',test),('stage112',list(examples()))]:
        yield label,T.cat([x for _,x,_ in rows]),T.cat([t for _,_,t in rows])


def outputs(x,w,ids,a,b):
    delta = a@b
    exceptions = ids.sort().values
    changed = w.clone()
    changed[ids] += delta
    rows = []
    for batch in x.split(512):
        z = batch@w.T
        best,pred = z.max(1)
        v,j = (batch@changed[exceptions].T).max(1)
        rows.append((pred,exceptions[j],v-best))
    return tuple(T.cat(t) for t in zip(*rows))


def metrics(base,alt,y,take):
    hits = int((take & (alt==y)).sum())
    lost = int((take & (base==y)).sum())
    assert not ((base==alt)&take).any()
    return [len(y),int((base==y).sum()),int(take.sum()),hits,lost,int((T.where(take,alt,base)==y).sum())]


def main():
    h,y,test = features()
    ids,mask = targets(y)
    data = list(datasets(test))
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed method dataset permille tokens baseline taken hits lost correct'.split())
        for seed in (116,117,118):
            w = restore(*read(seed,128,4,188))
            for method,a,b in banks(seed,h):
                for label,x,t in data:
                    base,alt,gap = outputs(x,w,ids,a,b)
                    assert not mask[base].any()
                    rank = gap.argsort(descending=True,stable=True).argsort()
                    for rate in (-1,1,5,10,20,50,100):
                        take = gap>0 if rate==-1 else rank<len(t)*rate//1000
                        out.writerow([seed,method,label,rate,*metrics(base,alt,t,take)])
                f.flush()


if __name__=='__main__':
    main()
