"""Bounded KV slots, either stage-parallel or request-parallel."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import sys
import tempfile
from time import perf_counter_ns as clock,thread_time_ns as cpu
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage353'))
from batch353 import T,build,Decoder,corpus,run,backbone,MODES,blocked

TILE = {1:48,2:32,4:96,8:32}
PATHS = ('direct','serial','pingpong','dual')


class Slot:
    def __init__(self,n):
        self.kv = T.zeros(n,3,2,2,96,24)
        self.state = [(self.kv[:,i,0],self.kv[:,i,1]) for i in range(3)]
        self.bans = T.zeros(n,2048,dtype=T.uint8)

    @T.inference_mode()
    def fill(self,decoder,group):
        a,c = clock(),cpu()
        self.y = backbone(decoder.args[0],group[:,:64],self.state).contiguous()
        return a,clock(),cpu()-c

    @T.inference_mode()
    def decode(self,decoder,tokens,mode,wins):
        a,c = clock(),cpu()
        self.bans.zero_()
        for t in range(32):
            if mode=='full3':
                self.bans.zero_()
                for j,history in enumerate(wins[:t].T.tolist()):
                    for token in blocked(history,3,32):
                        self.bans[j,token] = 1
            ids = tokens[63+t] if mode=='reference' or not t else wins[t-1]
            run(decoder,TILE[len(ids)],63+t,ids,self.kv,self.y,self.bans,wins[t])
        return a,clock(),cpu()-c

    def both(self,decoder,group,tokens,mode,wins):
        return self.fill(decoder,group),self.decode(decoder,tokens,mode,wins)


def execute(decoder,groups,mode,path,pools,depth=2,slot_type=Slot):
    count,n = len(groups),len(groups[0])
    slots = [slot_type(n) for _ in range(depth)]
    tokens = [g.T.int().contiguous() for g in groups]
    results = [T.empty(32,n,dtype=T.int32) for _ in groups]
    traces = [None]*count
    start = clock()
    if path=='dual':
        def worker(j):
            for i in range(j,count,2):
                traces[i] = slots[j].both(decoder,groups[i],tokens[i],mode,results[i])
        tasks = [pools[j].submit(worker,j) for j in range(2)]
        for job in tasks:
            job.result()
    elif path=='direct':
        for i,g in enumerate(groups):
            traces[i] = slots[i%depth].both(decoder,g,tokens[i],mode,results[i])
    else:
        # Producer and consumer have independent FIFO executors. No slot can
        # be overwritten until the prior decode using that slot completes.
        jobs = []
        def produce(slot,group,prior):
            if prior is not None:
                prior.result()
            return slot.fill(decoder,group)
        def consume(filled,slot,i):
            return filled.result(),slot.decode(decoder,tokens[i],mode,results[i])
        for i,g in enumerate(groups):
            slot = slots[i%depth]
            gap = 1 if path=='serial' else depth
            filled = pools[0].submit(produce,slot,g,jobs[i-gap] if i>=gap else None)
            jobs.append(pools[1].submit(consume,filled,slot,i))
        traces = [job.result() for job in jobs]
    elapsed = clock()-start
    for i,(p,d) in enumerate(traces):
        assert start<=p[0]<p[1]<=d[0]<d[1]<=start+elapsed
        if i>=depth:
            assert traces[i-depth][1][1]<=p[0]
    overlap = sum(max(0,min(p[1],d[1])-max(p[0],d[0])) for p,_ in traces for _,d in traces)
    return T.stack(results),[elapsed,*(sum(pair[j][1]-pair[j][0] for pair in traces) for j in (0,1)),
                             overlap,sum(p[2]+d[2] for p,d in traces),min(d[1] for _,d in traces)-start]


@T.inference_mode()
def bench(api,root=ROOT,paths=PATHS,streams=(1,4,8),modes=('greedy',),sizes=(16,),reps=8,offset=0,native=None):
    assert T.get_num_threads()==1
    decoder = Decoder(api,116)
    _,rows = corpus(ROOT.parent/'stage352')
    with ThreadPoolExecutor(1) as a, ThreadPoolExecutor(1) as b, (root/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['streams','groups','mode','rep','path','elapsed_ns','fill_ns','decode_ns',
                      'overlap_ns','cpu_ns','first_ns','flips'])
        for n in streams:
            for path in PATHS:
                execute(decoder,rows[:2*n].split(n),'greedy',path,(a,b))
            if native is not None:
                execute(decoder,rows[:2*n].split(n),'greedy','pingpong',(a,b),slot_type=native)
            for size in sizes:
                for mode in modes:
                    for rep in range(reps):
                        start = offset+(rep%2)*size*n
                        groups = rows[start:start+size*n].split(n)
                        assert len(groups)==size and len(groups[-1])==n
                        k = rep%len(paths)
                        trials = {}
                        for p in paths[k:]+paths[:k]:
                            depth = int(p[4:]) if p.startswith('ring') else 2
                            kind = native if p.startswith('cpp_') else Slot
                            trials[p] = execute(decoder,groups,mode,p.removeprefix('cpp_'),(a,b),depth,kind)
                        for p,(wins,timing) in trials.items():
                            flips = int((wins!=trials[paths[0]][0]).sum())
                            assert flips==0
                            out.writerow([n,size,mode,rep,p,*timing,flips])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        bench(build(tmp))
