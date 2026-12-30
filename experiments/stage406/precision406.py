"""Closed-loop replay with truncated, saturating unsigned time samples."""
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parent
ARMS=('bulk','s2','s4')


def groups():
    rows={}
    with (ROOT.parent/'stage401'/'raw.csv').open() as f:
        for r in csv.DictReader(f):
            key=tuple(int(r[k]) for k in ('path','phase','step'))
            rows.setdefault(key,{})[r['policy']]=r
    return rows


class State:
    def __init__(self):
        self.count=0
        self.mean=[0]*3

    def decision(self):
        phase=self.count%16
        return (phase,1) if phase<3 else (self.mean.index(min(self.mean)),0)

    def push(self,x):
        a,_=self.decision()
        self.mean[a]=x if self.count<3 else (self.mean[a]+x)//2
        self.count+=1


def replay(data,path,bits,scale):
    states=[State() for _ in range(6)]
    for (p,phase,step),g in sorted(data.items()):
        if p!=path:
            continue
        meta=g['bulk']
        ctx=2*('1','2','4').index(meta['cores'])+int(meta['cap']=='32')
        s=states[ctx]
        a,probe=s.decision()
        r=g[ARMS[a]]
        raw=int(r['feedback_us'])>>scale
        value=min(raw,(1<<bits)-1)
        s.push(value)
        yield ctx,a,probe,value,int(r['ns']),int(raw!=value)


if __name__=='__main__':
    data=groups()
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('path bits range_bits quantum_us changes saturations zeros ns reference_ns'.split())
        for path in (0,1):
            ref=list(replay(data,path,20,0))
            for bits in (4,6,8,10,12,14,16,18,20):
                for high in (16,17,18,19,20):
                    if high<bits:
                        continue
                    rows=list(replay(data,path,bits,high-bits))
                    w.writerow([path,bits,high,1<<(high-bits),
                                sum(x[1]!=y[1] for x,y in zip(rows,ref)),
                                sum(x[5] for x in rows),sum(x[3]==0 for x in rows),
                                sum(x[4] for x in rows),sum(x[4] for x in ref)])
