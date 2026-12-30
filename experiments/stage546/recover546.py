"""Compare one-way and reversible release on identical delay traces."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage547'))
from rearm547 import MODES, design
from time531 import demands, model, TAILS, SKEWS


class Recovery:
    def __init__(self,m):
        self.bound = 7 if m.startswith('tight') else 128
        self.restore = None if m=='once' else int(m.lstrip('abcdefghijklmnopqrstuvwxyz'))
        self.history = []
        self.streak = 0
        self.loose = False

    def __call__(self,valid):
        # Record the cap before the edge. Only subsequent requests see a change.
        cap = self.bound if self.loose else 3
        self.history.append(cap)
        self.streak = self.streak+1 if valid==self.loose else 0
        if self.streak==(self.restore if self.loose else 16):
            self.loose = not self.loose
            self.streak = 0
        return cap


def trial(m,h,t,k,s):
    delay,blocks = demands(h,t,k,s,4)
    controller = Recovery(m)
    trace,_ = model(16,'tail',s,'bypass',delay,reuse=False,block_override=blocks,
                    controller=controller)
    return trace,controller.history


def evaluate(job):
    m,p,h,t,k,s = job
    trace,caps = trial(m,h,t,k,s)
    lead = peak = opened = closed = stalled = exceptions = 0
    prev = 3
    for i,(r,cap) in enumerate(zip(trace,caps,strict=True)):
        locked = i>0 and trace[i-1][0] and not trace[i-1][1]
        opened += cap>prev
        closed += cap<prev
        stalled += int(cap<prev and locked)
        if r[0]:
            direction = 1 if r[2]<2048 else -1
            if direction*lead>=cap:
                assert locked
                exceptions += int(r[1])
            if r[1]:
                lead += direction
                peak = max(peak,abs(lead))
        prev = cap
    assert lead==0 and peak<=(7 if m.startswith('tight') else 128)
    return (*job,len(trace),len(trace)/h,opened,closed,stalled,exceptions,peak)


def write(root,jobs):
    with (root/'raw.csv').open('w') as f, ProcessPoolExecutor(4) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('policy placement mhz tail_ns skew seed cycles us opened closed stalled exceptions peak'.split())
        out.writerows(pool.map(evaluate,jobs,chunksize=24))


if __name__=='__main__':
    write(ROOT,((m,0,100,t,k,s) for m in ('once',*MODES) for t in TAILS
                for k in SKEWS for s in range(99,115)))
