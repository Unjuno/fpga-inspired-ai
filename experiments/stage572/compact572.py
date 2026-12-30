"""Share the smoothed probability column of every never-observed successor."""
from pathlib import Path
import sys
import numpy as np
import csv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage569'))
from rom569 import ROM, Direct, T, V
from full568 import fit, split, policy, data


class Compact(ROM):
    def __init__(self,counts):
        self.index = {key:i for i,key in enumerate(sorted(counts,key=len))}
        words = set(counts[()])
        if len(words)<V:
            words.add(next(i for i in range(V) if i not in words))
        reps = np.array(sorted(words))
        self.columns = np.empty(V,dtype=np.int64)
        if len(counts[()])<V:
            default = next(i for i,v in enumerate(reps) if v not in counts[()])
            self.columns.fill(default)
        self.columns[reps] = np.arange(len(reps))
        self.probs = np.empty((len(counts),len(reps)))
        self.probs[0] = Direct(counts).uni[reps]
        for key,i in self.index.items():
            if key:
                cnt = counts[key]
                p = self.probs[i]
                np.multiply(self.probs[self.index[key[1:]]],len(cnt),out=p)
                for y,n in cnt.items():
                    p[self.columns[y]] += n
                p /= sum(cnt.values())+len(cnt)
        self.top = self.probs.max(1)
        self.winner = reps[self.probs.argmax(1)]
        self.seen = np.array([len(key)==4 for key in self.index],dtype=np.int64)

    def __call__(self,inputs,config):
        small,w = super().__call__(inputs,config)
        return small.index_select(1,T.from_numpy(self.columns)),w


def main():
    base,_ = split()
    counts = fit(base)
    rom = ROM(counts)
    packed = Compact(counts)
    size = sum(v.nbytes for v in vars(packed).values() if isinstance(v,np.ndarray))
    assert packed.index==rom.index and np.array_equal(packed.winner,rom.winner)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain entries width bytes error changed'.split())
        for d in (0,329,364):
            error = changed = 0
            if d==0:
                for i in range(0,len(rom.index),256):
                    sl = slice(i,i+256)
                    assert np.array_equal(rom.probs[sl],packed.probs[sl][:,packed.columns])
            else:
                for st,key in ((564,'2'),(565,'8')):
                    config = policy(st,key)
                    for x in data(d)[:,:4].split(256):
                        p,w = rom(x,config)
                        q,v = packed(x,config)
                        error = max(error,float((p-q).abs().max()))
                        changed += int((w!=v).sum())
            assert error==0 and changed==0
            out.writerow([d,len(rom.index),packed.probs.shape[1],size,error,changed])


if __name__=='__main__':
    main()
