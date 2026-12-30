"""Schedule a shared memory port from two independent descriptors."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
PROFILES = ('fast','fixed','jitter','tail')
DEPTHS = (8,16)
SEEDS = range(41,45)
POLICIES = ('strict','bypass','round','empty')


def run(depth,profile,seed,policy,delay_override=None,limit=None,reuse=True,block_override=None,
        release_after=None,arm='reset',controller=None):
    assert depth in DEPTHS and policy in POLICIES
    rng = np.random.default_rng(seed)
    n = 256
    delay = {'fast':np.ones(n,int),'fixed':np.full(n,12),
             'jitter':rng.integers(1,25,n),'tail':np.where(rng.random(n)<0.08,64,3)}[profile]
    if delay_override is not None:
        delay = np.asarray(delay_override)
        assert delay.shape==(n,) and np.all(delay>=1)
    blocks = np.zeros(n,int) if profile in ('fast','fixed') else rng.integers(0,4,n)
    if block_override is not None:
        blocks = np.array(block_override,copy=True)
        assert blocks.shape==(n,) and blocks.dtype.kind in 'iu' and np.all(blocks>=0)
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
    writing = [False,False]
    priority = 0
    locked = None
    assert arm in ('reset','response','pop')
    armed = arm=='reset'
    drought = released = 0
    if release_after is not None:
        assert release_after>0 and limit is not None and policy=='bypass'
    while len(order)<64:
        assert t<100000
        heads = [i*size+taken[i]%size for i in (0,1)]
        selected = turn if heads[turn] in filled else 1-turn
        valid = heads[selected] in filled
        pop = t>=free and valid
        if t>=free and not pop and filled:
            stalls += 1
        used = [sent[i]-taken[i] for i in (0,1)]
        space = [used[i]<size or (reuse and pop and selected==i) for i in (0,1)]
        if controller is not None:
            assert limit is None and policy=='bypass'
            cap = controller(valid)
            space = [space[i] and (locked==i or sent[i]-sent[1-i]<cap) for i in (0,1)]
        if limit is not None:
            assert limit>=1 and abs(sent[0]-sent[1])<=limit
            space = [space[i] and sent[i]-sent[1-i]<limit for i in (0,1)]
        prefer = used.index(min(used)) if policy=='empty' and used[0]!=used[1] else priority
        eligible = [writing[i] and (policy=='strict' or space[i]) for i in (0,1)]
        flow = prefer if eligible[prefer] else 1-prefer
        if locked is not None:
            flow = locked
        request = writing[flow] and space[flow]
        full_stalls += int(any(writing) and not request)
        k = (sent[flow]//4*2+flow)*4+sent[flow]%4
        accept = request and blocks[k]==0
        ticket = flow*size+sent[flow]%size
        response = bool(pending and min(pending)[0]<=t)
        returned = src = 0
        if response:
            item = min(pending)
            pending.remove(item)
            _,_,index,returned = item
            assert returned not in filled
            src = address(index)
            filled.add(returned)
        job = due.pop(t,None)
        trace.append((request,accept,address(k) if request else 0,ticket,response,returned,src,
                      pop,-1 if job is None else tag(job)))
        if job is not None:
            order.append(job)
        if locked is not None:
            assert request and trace[-2][2:4]==trace[-1][2:4]
        locked = flow if request and not accept else None
        if locked is not None:
            blocks[k] -= 1
        for i in (0,1):
            if not writing[i] and sent[i]<128:
                writing[i] = True
        if accept:
            pending.append((t+int(delay[k]),t,k,ticket))
            sent[flow] += 1
            priority = 1-flow if policy in ('round','empty') or k%4==3 else flow
            if k%4==3:
                writing[flow] = False
        if pop:
            filled.remove(heads[selected])
            taken[selected] += 1
            free = t+4
            beat = taken[selected]%4
            turn = selected
            if beat==0:
                due[t+8] = (taken[selected]//4-1)*2+selected
                turn = 1-selected
        assert all(0<=sent[i]-taken[i]<=size for i in (0,1))
        if armed and release_after is not None and not released:
            drought = 0 if valid else drought+1
            if drought==release_after:
                released = t+1
                limit = None
        if (arm=='response' and response) or (arm=='pop' and pop):
            armed = True
        t += 1
    for i in (0,1):
        assert [j for j in order if j%2==i]==list(range(i,64,2))
    stats = [t,stalls,full_stalls,sum(i!=j for i,j in enumerate(order))]
    if release_after is not None:
        stats.append(released)
    return trace,stats


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('profile seed depth policy cycles blocked full_stalls changed'.split())
        for p in PROFILES:
            for seed in SEEDS:
                for d in DEPTHS:
                    for policy in POLICIES:
                        out.writerow([p,seed,d,policy,*run(d,p,seed,policy)[1]])
