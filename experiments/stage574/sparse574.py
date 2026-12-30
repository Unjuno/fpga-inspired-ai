"""Scale a shared unigram vector and store sparse suffix overrides."""
from pathlib import Path
import ctypes as C
import subprocess
import sys
import csv
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage569'))
from rom569 import ROM, Direct, T, V
from full568 import split, fit, data, policy


def pointers(*arrays):
    assert all(a.flags.c_contiguous for a in arrays)
    return [C.c_void_p(a.ctypes.data) for a in arrays]


class Sparse(ROM):
    def __init__(self,counts):
        self.index = {key:i for i,key in enumerate(sorted(counts,key=len))}
        self.base = Direct(counts).uni
        size = len(counts)
        self.scale = np.ones(size)
        self.top = np.empty(size)
        self.second = np.empty(size)
        self.winner = np.empty(size,dtype=np.int64)
        self.seen = np.array([len(k)==4 for k in self.index],dtype=np.int64)
        offsets,words,values = [0],[],[]
        for key,i in self.index.items():
            p = self.base.copy()
            changed = set()
            for j in reversed(range(len(key))):
                cnt = counts[key[j:]]
                d = len(cnt)
                total = sum(cnt.values())+d
                p *= d
                for word,n in cnt.items():
                    p[word] += n
                p /= total
                changed.update(cnt)
                self.scale[i] *= d/total
            cols = sorted(changed)
            words.extend(cols)
            values.extend(p[cols])
            offsets.append(len(words))
            self.top[i] = p.max()
            self.winner[i] = p.argmax()
            p[self.winner[i]] = -1
            self.second[i] = p.max()
        self.offsets = np.asarray(offsets,dtype=np.int32)
        self.words = np.asarray(words,dtype=np.uint16)
        self.values = np.asarray(values,dtype=np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'lookup.so'
            subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC',
                            str(ROOT/'kernel.cpp'),'-o',str(path)],check=True)
            self.lib = C.CDLL(str(path))
        self.lib.expand_rows.restype = None
        self.lib.expand_rows.argtypes = [C.c_int,C.c_int]+[C.c_void_p]*7
        self.args = pointers(self.base,self.scale,self.offsets,self.words,self.values)

    def lookup(self,inputs,config):
        stage,key,table = config
        ids = np.fromiter(map(self.find,inputs.tolist()),dtype=np.int64,count=len(inputs))
        peak = self.top[ids]
        addr = self.seen[ids]+2*(peak>=.5)+4*(peak>=.875)+8*(self.winner[ids]==inputs[:,3].numpy())
        w = table[addr]
        if stage==565:
            w[peak>=int(key)/16] = 16
        return ids,w

    def expand(self,ids):
        assert ids.ndim==1 and ids.dtype==np.int64 and ids.flags.c_contiguous
        assert np.all((ids>=0)&(ids<len(self.scale)))
        out = np.empty((len(ids),V))
        self.lib.expand_rows(len(ids),V,ids.ctypes.data,*self.args,out.ctypes.data)
        return T.from_numpy(out)

    def __call__(self,inputs,config):
        ids,w = self.lookup(inputs,config)
        return self.expand(ids),T.from_numpy(w)


def check():
    base,_ = split()
    counts = fit(base)
    ref,model = ROM(counts),Sparse(counts)
    assert ref.index==model.index
    assert np.array_equal(ref.top,model.top) and np.array_equal(ref.winner,model.winner)
    size = sum(a.nbytes for a in vars(model).values() if isinstance(a,np.ndarray))
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain entries overrides bytes error changed'.split())
        for d in (0,329,364):
            error = changed = 0
            if d==0:
                for i in range(0,len(counts),256):
                    ids = np.arange(i,min(i+256,len(counts)),dtype=np.int64)
                    p = ref.probs[ids]
                    q = model.expand(ids).numpy()
                    error = max(error,float(np.max(np.abs(p-q))))
                    changed += int((p.argmax(1)!=q.argmax(1)).sum())
                    assert np.array_equal(np.partition(p,-2,axis=1)[:,-2],model.second[ids])
            else:
                for st,key in ((564,'2'),(565,'8')):
                    config = policy(st,key)
                    for x in data(d)[:,:4].split(256):
                        p,w = ref(x,config)
                        q,v = model(x,config)
                        error = max(error,float((p-q).abs().max()))
                        changed += int((w!=v).sum())
            assert error<1e-14 and changed==0
            out.writerow([d,len(counts),len(model.words),size,error,changed])


if __name__=='__main__':
    check()
