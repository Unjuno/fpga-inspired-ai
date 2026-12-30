"""Check quantizer sensitivity outside the initial affinity traces."""
from pathlib import Path
import csv
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage406'))
from precision406 import State,ARMS


def trace(stage):
    g={}
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open() as f:
        for r in csv.DictReader(f):
            if r['action'] in ARMS:
                key=int(r['rep']),int(r['block']),r['profile']
                g.setdefault(key,{})[r['action']]=int(r['ns'])
                g[key]['bucket']=r['bucket']
    return [g[k] for k in sorted(g)]


def roll(jobs,bits,shift):
    state={}
    result=[]
    for job in jobs:
        s=state.setdefault(job['bucket'],State())
        arm,_=s.decision()
        ns=job[ARMS[arm]]
        code=(ns//1000)>>shift
        q=min(code,(1<<bits)-1)
        result.append((arm,ns,int(q!=code)))
        s.push(q)
    return result


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('stage bits quantum_us jobs changes saturations ns reference_ns'.split())
        for stage in (397,398):
            jobs=trace(stage)
            ref=roll(jobs,20,0)
            for bits,shift in ((20,0),(16,2),(14,4),(12,5),(12,6),(10,8),(8,10),(6,12)):
                rows=roll(jobs,bits,shift)
                w.writerow([stage,bits,1<<shift,len(rows),sum(a[0]!=b[0] for a,b in zip(rows,ref)),
                            sum(x[2] for x in rows),sum(x[1] for x in rows),sum(x[1] for x in ref)])
