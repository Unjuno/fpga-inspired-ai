"""Store only local suffix increments and intern equal parent/count pairs."""
from pathlib import Path
import sys
import subprocess
import tempfile
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage576'))
from win576 import Winner, T, C, V, pointers, split, fit, ROM, data, policy, setup, CONFIGS
from sparse574 import Direct


class Chain(Winner):
    def __init__(self,counts,merge=True):
        self.base = Direct(counts).uni
        self.index = {():0}
        parents,offsets,words,values,denoms = [0],[0,0],[],[],[1]
        seen = [0]
        memo = {}
        for key in sorted(counts,key=len):
            if not key:
                continue
            parent = self.index[key[1:]]
            items = tuple(sorted(counts[key].items()))
            sig = parent,items
            if merge and sig in memo:
                self.index[key] = memo[sig]
                continue
            self.index[key] = memo[sig] = len(parents)
            parents.append(parent)
            seen.append(int(len(key)==4))
            denoms.append(len(items)+sum(counts[key].values()))
            for w,c in items:
                words.append(w)
                values.append(c)
            offsets.append(len(words))
        assert len(parents)<=65536 and max(values)<=65535 and V==2048
        self.parent = np.asarray(parents,np.uint16)
        self.offsets = np.asarray(offsets,np.int32)
        self.words = np.asarray(words,np.uint16)
        self.values = np.asarray(values,np.uint16)
        self.denom = np.asarray(denoms,np.uint32)
        self.seen = np.asarray(seen,np.uint8)
        self.args = pointers(self.base,self.parent,self.offsets,self.words,self.values,self.denom)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'chain.so'
            subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC',
                            str(ROOT/'chain.cpp'),'-o',str(path)],check=True)
            self.lib = C.CDLL(str(path))
        self.lib.chain.restype = None
        self.lib.chain.argtypes = [C.c_int,C.c_int]+[C.c_void_p]*11
        self.mode = 0
        self.winner = np.empty(len(parents),np.int64)
        self.top = np.empty(len(parents))
        self.second = np.empty(len(parents))
        for i in range(0,len(parents),256):
            ids = np.arange(i,min(i+256,len(parents)),dtype=np.int64)
            p = self.expand(ids).numpy()
            self.winner[ids] = p.argmax(1)
            self.top[ids] = p.max(1)
            self.second[ids] = np.partition(p,-2,axis=1)[:,-2]

    def valid(self,ids):
        assert ids.ndim==1 and ids.dtype==np.int64
        assert np.all((ids>=0)&(ids<len(self.parent)))

    def expand(self,ids):
        self.valid(ids)
        out = np.empty((len(ids),V))
        self.lib.chain(len(ids),min(1,self.mode),*pointers(ids),*self.args,out.ctypes.data,None,None,None)
        return T.from_numpy(out)

    def reduce(self,ids,w,q):
        self.valid(ids)
        assert w.shape==ids.shape and q.shape==(len(ids),V)
        assert w.dtype==np.int64 and q.dtype==np.float64 and self.mode in (0,1,2,3)
        out = np.empty(len(ids),np.int64)
        self.lib.chain(len(ids),self.mode,*pointers(ids),*self.args,None,*pointers(w,q,out))
        return out


def check():
    base,_ = split()
    counts = fit(base)
    ref = ROM(counts)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('merge mode entries nodes updates bytes error flips'.split())
        for merge in (0,1):
            model = Chain(counts,merge)
            size = sum(a.nbytes for a in vars(model).values() if isinstance(a,np.ndarray))
            ids = np.array([model.index[k] for k in ref.index],np.int64)
            assert np.array_equal(model.seen[ids],ref.seen)
            assert np.array_equal(model.winner[ids],ref.winner)
            for mode in (0,1):
                model.mode = mode
                error = flips = 0
                for i in range(0,len(ids),256):
                    p = ref.probs[i:i+256]
                    q = model.expand(ids[i:i+256]).numpy()
                    error = max(error,float(np.abs(p-q).max()))
                    flips += int((p.argmax(1)!=q.argmax(1)).sum())
                assert error<1e-14 and (mode or error==0)
                out.writerow([merge,mode,len(ids),len(model.parent),len(model.words),size,error,flips])
                f.flush()


if __name__=='__main__':
    check()
