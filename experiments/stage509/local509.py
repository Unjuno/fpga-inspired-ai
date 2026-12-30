"""Split the read window between streams and arbitrate only their heads."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
PROFILES = ('fast','fixed','jitter','tail')
DEPTHS = (8,16)
SEEDS = range(41,45)
POLICIES = ('first','full','prefer')


INTERLEAVE = ('rotate','sticky')


def run(depth,profile,seed,policy,delay_override=None):
    assert depth in DEPTHS and policy in POLICIES+INTERLEAVE
    rng = np.random.default_rng(seed)
    n = 256
    delay = {'fast':np.ones(n,int),'fixed':np.full(n,12),
             'jitter':rng.integers(1,25,n),'tail':np.where(rng.random(n)<0.08,64,3)}[profile]
    if delay_override is not None:
        delay = np.asarray(delay_override)
        assert delay.shape==(n,) and np.all(delay>=1)
    blocks = np.zeros(n,int) if profile in ('fast','fixed') else rng.integers(0,4,n)
    def tag(j):
        return j%2*512+j//2
    def address(k):
        return tag(k//4)*4+k%4
    size = depth//2
    sent = [0,0]
    taken = [0,0]
    pending = []
    filled = set()
    due = {}
    trace = []
    order = []
    t = free = turn = selected = beat = stalls = full_stalls = 0
    start = 2
    while len(order)<64:
        assert t<100000
        heads = [i*size+taken[i]%size for i in (0,1)]
        if policy in INTERLEAVE:
            selected = turn if heads[turn] in filled else 1-turn
            valid = heads[selected] in filled
        elif beat==0:
            first = [i for i in (turn,1-turn) if heads[i] in filled]
            full = [i for i in first if all(heads[i]+b in filled for b in range(4))]
            candidates = first if policy=='first' else full if policy=='full' else full or first
            selected = candidates[0] if candidates else turn
            valid = bool(candidates)
        else:
            valid = heads[selected] in filled
        pop = t>=free and valid
        if t>=free and not pop and filled:
            stalls += 1
        k = sum(sent)
        flow = k//4%2
        space = sent[flow]-taken[flow]<size or (pop and selected==flow)
        request = k<n and t>=start and space
        full_stalls += int(k<n and t>=start and not space)
        accept = request and blocks[k]==0
        ticket = flow*size+sent[flow]%size
        response = bool(pending and min(pending)[0]<=t)
        returned = src = 0
        if response:
            item = min(pending)
            pending.remove(item)
            _,index,returned = item
            assert returned not in filled
            src = address(index)
            filled.add(returned)
        job = due.pop(t,None)
        trace.append((request,accept,address(k) if request else 0,ticket,response,returned,src,
                      pop,-1 if job is None else tag(job)))
        if job is not None:
            order.append(job)
        if request and not accept:
            blocks[k] -= 1
        if accept:
            pending.append((t+int(delay[k]),k,ticket))
            sent[flow] += 1
            if k%4==3:
                start = t+2
        if pop:
            filled.remove(heads[selected])
            taken[selected] += 1
            free = t+4
            beat = taken[selected]%4
            if policy=='rotate':
                turn = 1-selected
            elif policy=='sticky':
                turn = selected
            if beat==0:
                due[t+8] = (taken[selected]//4-1)*2+selected
                turn = 1-selected
        assert all(0<=sent[i]-taken[i]<=size for i in (0,1))
        t += 1
    for i in (0,1):
        assert [j for j in order if j%2==i]==list(range(i,64,2))
    return trace,[t,stalls,full_stalls,sum(i!=j for i,j in enumerate(order))]


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('profile seed depth policy cycles blocked full_stalls changed'.split())
        for p in PROFILES:
            for seed in SEEDS:
                for d in DEPTHS:
                    for policy in POLICIES:
                        out.writerow([p,seed,d,policy,*run(d,p,seed,policy)[1]])
