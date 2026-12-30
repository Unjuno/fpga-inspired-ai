"""Materialize count distributions for every observed training suffix."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage568'))
from full568 import T, Direct, main, V


class ROM:
    def __init__(self,counts):
        self.index = {key:i for i,key in enumerate(sorted(counts,key=len))}
        self.probs = np.empty((len(counts),V))
        self.probs[0] = Direct(counts).uni
        for key,i in self.index.items():
            if key:
                p = self.probs[i]
                cnt = counts[key]
                np.multiply(self.probs[self.index[key[1:]]],len(cnt),out=p)
                for word,n in cnt.items():
                    p[word] += n
                p /= sum(cnt.values())+len(cnt)
        self.top = self.probs.max(1)
        self.winner = self.probs.argmax(1)
        self.seen = np.array([len(key)==4 for key in self.index],dtype=np.int64)

    def find(self,row):
        key = tuple(row)
        while key not in self.index:
            key = key[1:]
        return self.index[key]

    def __call__(self,inputs,config):
        stage,key,table = config
        idx = np.fromiter(map(self.find,inputs.tolist()),dtype=np.int64,count=len(inputs))
        p = self.top[idx]
        addr = self.seen[idx]+2*(p>=.5)+4*(p>=.875)+8*(self.winner[idx]==inputs[:,3].numpy())
        w = table[addr]
        if stage==565:
            w[p>=int(key)/16] = 16
        return T.from_numpy(self.probs[idx]),T.from_numpy(w)


if __name__=='__main__':
    main(ROOT,ROM)
