"""Wall-clock replay with a bounded two-slot prefill/decode pipeline."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from bisect import bisect_right
import csv
import sys
import tempfile
from time import sleep,perf_counter_ns as now
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage362'))
from native362 import NativeSlot,compile_native
from pipe359 import T,Decoder,corpus,execute

POLICIES = ('fixed4','fixed8','ready4','ready8','wait8')
LOADS = ('light','steady','burst','backlog')


def arrivals(load,count):
    if load=='burst':
        return [(i//16)*24_000_000+(i%16)*100_000 for i in range(count)]
    return [i*{'light':4_000_000,'steady':1_500_000,'backlog':0}[load] for i in range(count)]


def choose(policy,available,remaining,age):
    cap = int(policy[-1])
    if policy.startswith('fixed'):
        return cap if available>=min(cap,remaining) else 0
    if policy=='wait8' and available<min(8,remaining) and age<1_000_000:
        return 0
    return min(cap,1<<(available.bit_length()-1))


class Bank:
    def __init__(self):
        self.kv = T.zeros(8,3,2,2,96,24)
        self.bans = T.zeros(8,2048,dtype=T.uint8)

    def view(self,n):
        slot = NativeSlot.__new__(NativeSlot)
        slot.kv = self.kv[:n]
        slot.state = [(slot.kv[:,i,0],slot.kv[:,i,1]) for i in range(3)]
        slot.bans = self.bans[:n]
        return slot


def launch(decoder,rows,dates,policy,pools,banks,mode='greedy',select=choose):
    a,b = pools
    queue = deque()
    completed = []
    def consume(fill,slot,group,n,index):
        p = fill.result()
        wins = T.empty(len(group),32,dtype=T.int32).T.contiguous()
        d = slot.decode(decoder,group.T.int().contiguous(),mode,wins)
        return p,d,index,wins.T[:n]

    start = now()
    i = 0
    while i<len(rows):
        if len(queue)==len(banks):
            completed.append(queue.popleft().result())
        t = now()-start
        ready = bisect_right(dates,t)-i
        if not ready:
            sleep((dates[i]-t)/1e9)
            continue
        width = select(policy,ready,len(rows)-i,t-dates[i])
        if not width:
            target = dates[min(i+int(policy[-1]),len(rows))-1]
            if policy=='wait8':
                target = min(target,dates[i]+1_000_000)
            sleep(max(0,target-t)/1e9)
            continue
        n = min(width,len(rows)-i)
        assert n<=ready
        group = rows[i:i+n]
        if n<width:
            group = T.cat((group,group[-1:].expand(width-n,-1)))
        slot = banks[(len(completed)+len(queue))%len(banks)].view(width)
        launch_at = now()-start
        filled = a.submit(slot.fill,decoder,group)
        done = b.submit(consume,filled,slot,group,n,(i,n,width,ready,launch_at))
        queue.append(done)
        i += n
    completed.extend(job.result() for job in queue)
    records = []
    for j,(p,d,(index,n,width,ready,at),wins) in enumerate(completed):
        if j>=len(banks):
            assert completed[j-len(banks)][1][1]<=start+at
        if j:
            assert completed[j-1][1][1]<=d[0]
        assert len(records)==index and p[1]<=d[0]
        for k in range(index,index+n):
            records.append([k,dates[k],at,p[0]-start,p[1]-start,d[0]-start,d[1]-start,j,width,n,ready])
    return records,T.cat([job[-1] for job in completed])


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    decoder = Decoder(api,116)
    _,rows = corpus(ROOT.parent/'stage364')
    with ThreadPoolExecutor(1) as a,ThreadPoolExecutor(1) as b,(ROOT/'raw.csv').open('w') as f:
        pools,banks = (a,b),[Bank(),Bank()]
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['load','rep','policy','request','arrival','launch','fill_start','fill_end',
                      'decode_start','finish','group','width','used','ready','flips'])
        for n in (1,2,4,8):
            launch(decoder,rows[:2*n],[0]*(2*n),f'fixed{n}',pools,banks)
        for rep in range(5):
            group = rows[rep*67:(rep+1)*67]
            baseline,_ = execute(decoder,group.split(1),'greedy','direct',pools)
            expected = baseline[:,:,0]
            for load in LOADS:
                dates = arrivals(load,len(group))
                for policy in POLICIES[rep:]+POLICIES[:rep]:
                    records,wins = launch(decoder,group,dates,policy,pools,banks)
                    assert wins.shape==expected.shape
                    for record,flips in zip(records,(wins!=expected).sum(1).tolist()):
                        out.writerow([load,rep,policy,*record,flips])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_native(tmp))
