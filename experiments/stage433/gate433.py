"""Compare padded decode with compact live-lane specializations."""
from pathlib import Path
from time import perf_counter_ns
import csv
import ctypes as C
import tempfile
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage393'))
from stream393 import T,Decoder,corpus,chunked,cases,bound,differences,run
from batch353 import build

MODES=('pad','round','exact','tile')


def compile_gate(tmp):
    api=build(tmp,source=ROOT/'gated.cpp')
    p,i=C.c_void_p,C.c_int
    api.gated_chunk.argtypes=[p]+[i]*5+[p]*7+[i,p]
    api.gated_chunk.restype=i
    api.paged.argtypes=[p]+[i]*4+[p]*7
    api.paged.restype=i
    return api


def execute(decoder,pre,y,caps,stop,width,mode,budget,record):
    pool=T.full((12,budget,24),float('nan'))
    out=T.full((64,32),-1,dtype=T.int32)
    trace=T.zeros(64,31,96) if record else None
    hist=T.zeros(8,dtype=T.int32)
    stats=T.empty(3,dtype=T.int32)
    ns=ticks=blocked=0
    for j in range(0,64,width):
        args=(decoder.ptrs,width,8,budget,8 if budget>=bound(caps.tolist()) else 7,stop,
              caps[j:].data_ptr(),pre[j:].data_ptr(),pool.data_ptr(),y[j:].data_ptr(),
              out[j:].data_ptr(),trace[j:].data_ptr() if record else None,stats.data_ptr(),
              MODES.index(mode),hist.data_ptr())
        start=perf_counter_ns()
        t=decoder.api.gated_chunk(*args)
        ns+=perf_counter_ns()-start
        assert t>=0
        ticks+=t
        blocked+=int(stats[0])
    counts=hist.tolist()
    assert ticks==sum(counts)
    useful=sum(i*n for i,n in enumerate(counts,1))
    assert useful==int((out>=0).sum())-64
    issued=sum(n*(8 if mode=='pad' else 1<<(i-1).bit_length() if mode=='round' else i)
               for i,n in enumerate(counts,1))
    return out,trace,[ticks,blocked,useful,issued,*counts,ns]


@T.inference_mode()
def main(api,timing):
    assert T.get_num_threads()==1
    stage=434 if timing else 433
    _,rows=corpus(ROOT.parent/('stage364' if timing else 'stage352'))
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed block profile width budget rep mode flips words ticks blocked useful issued n1 n2 n3 n4 n5 n6 n7 n8 ns'.split())
        for seed in ([117] if timing else [116,118]):
            decoder=Decoder(api,seed)
            for block in range(3 if timing else 2):
                pre,y=chunked(decoder,rows[64*block:64*block+64],16)
                for name,caps,stop in cases(block):
                    size=bound(caps.tolist())
                    _,_,ref,t0=run(decoder,(None,pre,T.empty(12,size,24)),y,caps,stop,8,size,8,True)
                    for width in (8,16,64):
                        for budget in ([size] if timing else [size,32]):
                            for rep in (range(-1,4) if timing else [0]):
                                for mode in MODES[rep:]+MODES[:rep]:
                                    out,trace,stats=execute(decoder,pre,y,caps,stop,width,mode,budget,not timing)
                                    if rep>=0:
                                        w.writerow([seed,block,name,width,budget,rep,mode,int((out!=ref).sum()),
                                                    '' if timing else differences(trace,t0),*stats])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        api=compile_gate(tmp)
        main(api,False)
        main(api,True)
