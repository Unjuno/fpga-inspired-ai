"""Keep two distinct successors per resident context with saturated frequencies."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage234'))
from tournament import T,Cache,features,datasets
from history import read,packed,inputs,score,unique


class Dual(Cache):
    def __init__(self,prompt,mode):
        self.mode = mode
        super().__init__(prompt)

    def push(self,token):
        for key,entries in self.slots():
            if key not in entries and len(entries)==2:
                del entries[next(iter(entries))]
            recent,n,other,m = entries.get(key,(-1,0,-1,0))
            if token==recent:
                pair = recent,min(3,n+1),other,m
            elif token==other:
                pair = other,min(3,m+1),recent,n
            else:
                pair = token,1,recent,n
            entries[key] = pair
        self.hist.append(token)

    def pair(self):
        for key,entries in self.slots():
            if key in entries:
                return entries[key]
        return -1,0,-1,0

    def choose(self):
        a,n,b,m = self.pair()
        if self.mode=='frequent':
            return (b if m>n else a),a>=0
        if self.mode=='alternate':
            return (b if m else a),a>=0
        if self.mode=='unique':
            return a,a>=0 and not m
        return a,a>=0

    def observe(self,token,base,generated):
        self.push(token)


def trace(t):
    pairs = []
    for row in t.view(-1,95).tolist():
        state = Dual([],'recent')
        for token in row:
            pairs.append(state.pair())
            state.push(token)
    return T.tensor(pairs).T


def main():
    _,_,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('dataset seed mode tokens baseline second accepted hits lost correct'.split())
        for dataset,x,t in datasets(test):
            a,n,b,m = trace(t)
            for seed in (116,117,118):
                c,index = read(seed,128,4,188)
                _,q,s = packed(c,index)
                codes,inv,*_ = unique(index[:21])
                rows = []
                for batch,i,j in zip(x.split(512),a.split(512),b.split(512)):
                    _,_,v,_ = inputs(batch,q,s)
                    z = score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
                    pos = T.arange(len(i))
                    rows.append(T.stack([z.argmax(1),z[pos,i.clamp_min(0)],z[pos,j.clamp_min(0)]],1))
                pred,za,zb = T.cat(rows).T
                before = pred==t
                policies = {'recent':a,'frequent':T.where(m>n,b,a),'alternate':T.where(m>0,b,a),
                            'unique':T.where(m>0,-1,a),'rerank':T.where((m>0)&(zb>za),b,a)}
                for mode,alt in policies.items():
                    after = T.where(alt>=0,alt,pred)==t
                    out.writerow([dataset,seed,mode,len(t),int(before.sum()),int((m>0).sum()),
                                  int((alt>=0).sum()),int((after&~before).sum()),
                                  int((before&~after).sum()),int(after.sum())])
                f.flush()


if __name__=='__main__':
    main()
