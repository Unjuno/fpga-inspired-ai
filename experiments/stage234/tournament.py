"""Compare competing predictions before admitting each observed transition."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
for n in (220,229):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from adaptive import Cache,T,update
from ways import features,datasets,predict


class Tournament(Cache):
    def __init__(self,prompt,mode):
        super().__init__([])
        self.counters = [2]*64
        self.mode = mode
        for token in prompt[1:]:
            self.observe(token,token,False)

    def query_pair(self):
        choices = {2:-1,3:-1}
        for key,entries in self.slots():
            choices[len(key)] = entries.get(key,-1)
        return choices[3],choices[2]

    def address(self):
        if self.mode=='set':
            return (self.hist[-2]+8*self.hist[-1])%64
        return 0

    def choose(self):
        long,short = self.query_pair()
        if min(long,short)<0:
            v = max(long,short)
            return v,v>=0
        if self.mode=='abstain':
            return long,long==short
        if self.mode=='short':
            return short,True
        if self.mode=='long':
            return long,True
        return (long if self.counters[self.address()]>=2 else short),True

    def observe(self,token,base,generated):
        long,short = self.query_pair()
        if min(long,short)>=0 and long!=short and token in (long,short):
            i = self.address()
            self.counters[i] = update(self.counters[i],token==long)
        self.push(token)


def trace(t,mode):
    rows = []
    for window in t.view(-1,95).tolist():
        state = Tournament([],mode)
        for token in window:
            long,short = state.query_pair()
            v,take = state.choose()
            conflict = min(long,short)>=0 and long!=short
            rows.append([v if take else -1,conflict,conflict and long==token,conflict and short==token])
            state.observe(token,token,False)
    return T.tensor(rows).T


def main():
    _,_,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('dataset seed mode tokens baseline conflicts long_wins short_wins accepted hits lost correct'.split())
        for dataset,x,t in datasets(test):
            base = {s:T.cat(list(predict(x,s))) for s in (116,117,118)}
            for mode in ('long','short','abstain','global','set'):
                alt,conf,l,s = trace(t,mode)
                for seed,pred in base.items():
                    after = T.where(alt>=0,alt,pred)==t
                    before = pred==t
                    out.writerow([dataset,seed,mode,len(t),int(before.sum()),int(conf.sum()),int(l.sum()),
                                  int(s.sum()),int((alt>=0).sum()),int((after&~before).sum()),
                                  int((before&~after).sum()),int(after.sum())])
                f.flush()


if __name__=='__main__':
    main()
