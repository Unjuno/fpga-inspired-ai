"""Bounded producer/consumer prefill and chunk-local greedy decoding."""
import csv
import ctypes as C
from queue import SimpleQueue, Empty
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns as now
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage391'))
from chunk391 import T,Decoder,compile_pages,corpus,fill,profiles,bound,chunked,run
from direct384 import differences

POLICIES=('bulk','serial','pingpong','dual')


def build(tmp):
    api=compile_pages(tmp)
    api.paged_chunk.argtypes=[C.c_void_p]+[C.c_int]*5+[C.c_void_p]*7
    api.paged_chunk.restype=C.c_int
    return api


def cases(block):
    mixes=dict(profiles(block))
    for name,limits,stop in [('short',[4]*64,-1),('long',[32]*64,-1),
                             ('stop',[32]*64,32),('one',mixes['one'],-1),
                             ('uniform',mixes['uniform'],-1),('bypass',mixes['bypass'],-1)]:
        yield name,T.tensor(limits,dtype=T.int32),stop


@T.inference_mode()
def stream(executor,decoder,rows,caps,stop,width,policy,record=False,*,workers=2):
    assert width in (8,16,32) and caps.shape==(64,) and caps.dtype==T.int32 and caps.is_contiguous()
    begin=now()
    size=bound(caps.tolist())
    count=64//width
    parallel=policy in ('dual','stripe','queue')
    assert workers==2 or (workers==4 and policy in ('stripe','queue') and count>=4)
    slots=workers if parallel else (2 if policy=='pingpong' else 1)
    n=64 if policy=='bulk' else width
    pre=T.empty(slots,n,3,2,2,64,24)
    key=T.empty(workers if parallel else 1,width,2,64,24)
    pool=T.empty(len(key),12,size,24)
    y=T.empty(slots,n,96)
    out=T.full((64,32),-1,dtype=T.int32)
    trace=T.zeros(64,31,96) if record else None
    events=[]

    @T.inference_mode()
    def produce(i,owner=None):
        start=now()
        s=i%slots if owner is None else owner
        j=i*width if policy=='bulk' else 0
        dest=pre[s,j:j+width]
        y[s,j:j+width].copy_(fill(decoder.args[0],rows[i*width:(i+1)*width],dest,key[s%len(key)]))
        return start,now()

    @T.inference_mode()
    def consume(i,interval,owner=None):
        s=i%slots if owner is None else owner
        start=now()
        j=i*width
        stats=T.empty(3,dtype=T.int32)
        ticks=decoder.api.paged_chunk(decoder.ptrs,n,8,size,8,stop,caps[j:].data_ptr(),
                    pre[s].data_ptr(),pool[s%len(pool)].data_ptr(),y[s].data_ptr(),
                    out[j:].data_ptr(),trace[j:].data_ptr() if record else None,stats.data_ptr())
        end=now()
        assert ticks>=0 and int(stats[0])==0
        return (*interval,start,end,ticks)

    def both(i):
        return consume(i,produce(i))

    if policy=='bulk':
        intervals=[produce(i) for i in range(count)]
        events.append(consume(0,(intervals[0][0],intervals[-1][1])))
    elif policy=='serial':
        events=[both(i) for i in range(count)]
    elif policy=='pingpong':
        pending=executor.submit(produce,0)
        for i in range(count):
            interval=pending.result()
            if i+1<count:
                pending=executor.submit(produce,i+1)
            events.append(consume(i,interval))
    elif policy=='dual':
        for i in range(0,count,2):
            other=executor.submit(both,i+1)
            events.extend((both(i),other.result()))
    elif policy in ('stripe','queue'):
        events=[None]*count
        work=SimpleQueue()
        if policy=='queue':
            for i in range(count):
                work.put(i)

        def worker(owner):
            for i in range(owner,count,workers) if policy=='stripe' else range(count):
                if policy=='queue':
                    try:
                        i=work.get_nowait()
                    except Empty:
                        break
                events[i]=consume(i,produce(i,owner),owner)

        pending=[executor.submit(worker,i) for i in range(1,workers)]
        worker(0)
        for future in pending:
            future.result()
        assert all(events)
    else:
        raise ValueError(policy)
    total=now()-begin
    overlap=sum(max(0,min(b,d)-max(a,c)) for a,b,_,_,_ in events for _,_,c,d,_ in events)
    # First completed input-order group. Bulk exposes all results at return.
    return out,trace,[sum(e[4] for e in events),events[0][3]-begin,total,overlap]


@T.inference_mode()
def main(api,executor,timing):
    assert T.get_num_threads()==1
    stage=394 if timing else 393
    _,rows=corpus(ROOT.parent/'stage352')
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed block profile width rep policy steps flips words ticks first_ns total_ns overlap_ns'.split())
        for seed in ([116] if timing else [116,118]):
            decoder=Decoder(api,seed)
            for block in range(3 if timing else 2):
                batch=rows[64*block:64*block+64]
                pre,y=chunked(decoder,batch,16)
                for name,caps,stop in cases(block):
                    size=bound(caps.tolist())
                    pool=T.empty(12,size,24)
                    _,_,ref,t0=run(decoder,(None,pre,pool),y,caps,stop,8,size,8,True)
                    steps=int((ref>=0).sum())-64
                    for width in ([16] if timing else [8,16,32]):
                        for rep in (range(-1,4) if timing else [0]):
                            for p in POLICIES[rep:]+POLICIES[:rep]:
                                out,trace,stats=stream(executor,decoder,batch,caps,stop,width,p,not timing)
                                if rep>=0:
                                    w.writerow([seed,block,name,width,rep,p,steps,int((out!=ref).sum()),
                                                '' if timing else differences(trace,t0),*stats])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as executor:
        api=build(tmp)
        main(api,executor,False)
        main(api,executor,True)
