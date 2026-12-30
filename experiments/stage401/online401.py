"""Live, selected-action-only feedback during CPU affinity changes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import os
import sys
import tempfile
from time import perf_counter_ns as now, process_time_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage397'))
from control397 import T,Decoder,build,corpus,stream,ACTIONS
ARMS=('bulk','s2','s4')
POLICIES=ARMS+('capacity','blind','aware')


class Controller:
    def __init__(self,period=16,shift=1):
        self.states={}
        self.period=period
        self.shift=shift

    def choose(self,key):
        visits,means=self.states.get(key,(0,[0]*3))
        phase=visits%self.period
        idx=phase if phase<3 else min(range(3),key=means.__getitem__)
        return ARMS[idx],int(phase<3)

    def update(self,key,arm,us):
        visits,means=self.states.get(key,(0,[0]*3))
        idx=ARMS.index(arm)
        assert 1<=us<=1048575
        means[idx]=us if visits<3 else means[idx]+((us-means[idx])>>self.shift)
        self.states[key]=(visits+1,means)


def choose(policy,controllers,cores,cap):
    if policy in ARMS:
        return policy,0,None
    if policy=='capacity':
        return {1:'bulk',2:'s2',4:'s4'}[cores],0,None
    key=(cores if policy=='aware' else 0,cap)
    return *controllers[policy].choose(key),key


def execute(executor,decoder,batch,caps,arm):
    workers,width,policy=ACTIONS[arm]
    return stream(executor,decoder,batch,caps,-1,width,policy,workers=max(2,workers))[0]


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    available=sorted(os.sched_getaffinity(0))
    assert len(available)>=4
    _,rows=corpus(ROOT.parent/'stage364')
    decoder=Decoder(api,118)
    caps={n:T.full((64,),n,dtype=T.int32) for n in (4,32)}
    paths=[(4,1,2,4,2,1),(1,2,4,2,1,4)]
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('path phase cores step block cap order policy arm probe feedback_us ns cpu_ns flips'.split())
        for path,schedule in enumerate(paths):
            controllers={p:Controller() for p in ('blind','aware')}
            for phase,cores in enumerate(schedule):
                os.sched_setaffinity(0,available[:cores])
                # New worker threads inherit the phase mask before any inference.
                with ThreadPoolExecutor(3) as executor:
                    for arm in ARMS:
                        execute(executor,decoder,rows[:64],caps[4],arm)
                    for step in range(16):
                        cap=(4,32)[step%2]
                        block=(step//2+phase+path)%5
                        batch=rows[64*block:64*block+64]
                        assert len(batch)==64
                        results={}
                        k=(phase*16+step+path)%len(POLICIES)
                        for order,p in enumerate(POLICIES[k:]+POLICIES[:k]):
                            cpu=process_time_ns()
                            start=now()
                            arm,probe,key=choose(p,controllers,cores,cap)
                            out=execute(executor,decoder,batch,caps[cap],arm)
                            us=min(1048575,max(1,(now()-start)//1000))
                            if key is not None:
                                controllers[p].update(key,arm,us)
                            ns=now()-start
                            results[p]=(out,order,arm,probe,us,ns,process_time_ns()-cpu)
                        for p,(out,order,arm,probe,us,ns,cpu) in results.items():
                            flips=int((out!=results['bulk'][0]).sum())
                            w.writerow([path,phase,cores,step,block,cap,order,p,arm,probe,us,ns,cpu,flips])
                    f.flush()


if __name__=='__main__':
    original=os.sched_getaffinity(0)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            main(build(tmp))
    finally:
        os.sched_setaffinity(0,original)
