"""Four-word job slots and independent execution before ordered delivery."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
POLICIES = ('stream','complete','skip','hybrid')
PROFILES = ('fast','fixed','jitter','tail')
DEPTHS = (8,16)
SEEDS = range(41,45)


def run(depth,profile,seed,policy,period=1,limit=64):
    assert depth in DEPTHS and policy in POLICIES and 1<=limit<=64
    rng = np.random.default_rng(seed)
    n = 256
    delay = {'fast':np.ones(n,int),'fixed':np.full(n,12),
             'jitter':rng.integers(1,25,n),'tail':np.where(rng.random(n)<0.08,64,3)}[profile]
    blocks = np.zeros(n,int) if profile in ('fast','fixed') else rng.integers(0,4,n)
    def tag(j):
        return j%2*512+j//2
    def address(k):
        return tag(k//4)*4+k%4
    slots = depth//4
    live = {}
    filled = set()
    pending = []
    due = {}
    waiting = set()
    trace = []
    t = sent = free = beat = delivered = peak = bypass = stalls = 0
    writing = reading = None
    order = []
    while delivered<64:
        assert t<100000
        issue = None
        if t>0 and writing is None and sent<n and len(live)<slots and sent//4<delivered+limit:
            issue = next(i for i in range(slots) if i not in live)
        if reading is None and live and t>=free:
            by_age = sorted(live,key=live.get)
            oldest = by_age[0]
            full = [i for i in by_age if all(i*4+j in filled for j in range(4))]
            if policy=='stream':
                reading = oldest
            elif policy=='complete':
                reading = oldest if oldest in full else None
            elif full:
                reading = full[0]
            elif policy=='hybrid' and 4*oldest in filled:
                reading = oldest
        pop = reading is not None and t>=free and 4*reading+beat in filled
        if t>=free and not pop and filled:
            stalls += 1
        request = writing is not None
        ticket = writing*4+sent%4 if request else 0
        accept = request and blocks[sent]==0
        response = bool(pending and min(pending)[0]<=t and t%period==0)
        returned = src = 0
        if response:
            item = min(pending)
            pending.remove(item)
            _,k,returned = item
            src = address(k)
            assert returned not in filled
            filled.add(returned)
        job = due.pop(t,None)
        trace.append((request,accept,address(sent) if request else 0,ticket,response,returned,src,
                      pop,-1 if job is None else tag(job)))
        if job is not None:
            assert job not in waiting and job>=delivered
            waiting.add(job)
            order.append(job)
        if delivered in waiting:
            waiting.remove(delivered)
            delivered += 1
        peak = max(peak,len(waiting))
        if request and not accept:
            blocks[sent] -= 1
        if accept:
            pending.append((t+int(delay[sent]),sent,ticket))
            sent += 1
            if sent%4==0:
                writing = None
        if issue is not None:
            live[issue] = sent//4
            writing = issue
        if pop:
            if beat==0:
                bypass += int(live[reading]!=min(live.values()))
            filled.remove(4*reading+beat)
            free = t+4
            beat = (beat+1)%4
            if not beat:
                due[t+8] = live.pop(reading)
                reading = None
        t += 1
    assert sorted(order)==list(range(64)) and not filled and not pending and not live
    return trace,[t,stalls,bypass,peak,sum(i!=j for i,j in enumerate(order))]


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('profile seed depth policy cycles blocked bypass peak changed'.split())
        for p in PROFILES:
            for seed in SEEDS:
                for d in DEPTHS:
                    for policy in POLICIES:
                        out.writerow([p,seed,d,policy,*run(d,p,seed,policy)[1]])
