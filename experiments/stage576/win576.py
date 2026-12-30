"""Skip neural rows whose top count margin dominates every neural vote."""
from pathlib import Path
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
for n in (570,574):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from sparse574 import Sparse, V, T, C, pointers, split, fit, data, policy
from inplace570 import inplace
from full568 import train
from rom569 import ROM

CONFIGS = ((564,'2'),(565,'8'),(565,'14'))


class Winner(Sparse):
    def __init__(self,counts):
        super().__init__(counts)
        self.lib.winners.restype = None
        self.lib.winners.argtypes = [C.c_int,C.c_int]+[C.c_void_p]*9

    def decide(self,ids,w):
        margin = self.top[ids]-self.second[ids]
        return (w==16)|(w*margin>16-w+1e-12)

    def reduce(self,ids,w,q):
        assert ids.shape==w.shape==(len(q),) and q.shape==(len(ids),V)
        assert ids.dtype==w.dtype==np.int64 and q.dtype==np.float64
        assert np.all((ids>=0)&(ids<len(self.scale))) and np.all((w>=0)&(w<=16))
        out = np.empty(len(ids),dtype=np.int64)
        self.lib.winners(len(ids),V,*pointers(ids),*self.args,*pointers(w,q,out))
        return out

    def predict(self,net,x,config,guard):
        ids,w = self.lookup(x,config)
        skip = self.decide(ids,w) if guard else (w==16)
        result = self.winner[ids]
        take = np.flatnonzero(~skip)
        if len(take):
            q = net(x[T.from_numpy(take)]).double().softmax(-1).numpy()
            result[take] = self.reduce(ids[take],w[take],q)
        return result,int(skip.sum())


def setup():
    base,_ = split()
    return train((201,'0123','flat','soft'),trainset=base),fit(base)


@T.inference_mode()
def check(net,counts):
    model,ref = Winner(counts),ROM(counts)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage policy domain n basic guarded basic_flips guarded_flips hits'.split())
        for d in (329,364):
            rows = data(d)
            for st,key in CONFIGS:
                config = policy(st,key)
                basic = guarded = f0 = f1 = hits = 0
                for b in rows.split(256):
                    x = b[:,:4]
                    p,w = ref(x,config)
                    want = inplace(net,x,p,w,False).argmax(1).numpy()
                    a,n = model.predict(net,x,config,False)
                    z,m = model.predict(net,x,config,True)
                    basic += n
                    guarded += m
                    f0 += int((a!=want).sum())
                    f1 += int((z!=want).sum())
                    hits += int((z==b[:,4].numpy()).sum())
                out.writerow([st,key,d,len(rows),basic,guarded,f0,f1,hits])
                f.flush()


if __name__=='__main__':
    check(*setup())
