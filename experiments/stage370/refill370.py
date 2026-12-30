"""Continuous assignment of decode lanes with per-request KV indexing."""
from pathlib import Path
import csv
import ctypes as C
import tempfile
import sys
from time import perf_counter_ns
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage353'))
from batch353 import T,Decoder,build,corpus,backbone

POLICIES = ('fixed','refill','sorted','longest')


def compile_refill(folder):
    api = build(folder,source=ROOT/'refill.cpp')
    p,i = C.c_void_p,C.c_int
    api.serve_batch.argtypes = [p,i,i,i,i,p,p,p,p,p,p]
    api.serve_batch.restype = i
    return api


def prepare(decoder,rows):
    n = len(rows)
    kv = T.zeros(n+1,3,2,2,96,24)
    state = [(kv[:n,i,0],kv[:n,i,1]) for i in range(3)]
    y = backbone(decoder.args[0],rows[:,:64],state)
    return kv,y.contiguous()


def serve(decoder,kv,y,limits,width,policy,stop=-1):
    n = len(limits)
    assert limits.dtype==T.int32 and limits.is_contiguous() and limits.shape==(n,)
    assert kv.shape==(n+1,3,2,2,96,24) and y.shape==(n,96)
    out = T.full((n,32),-1,dtype=T.int32)
    lengths = T.empty(n,dtype=T.int32)
    finish = T.empty_like(lengths)
    start = perf_counter_ns()
    ticks = decoder.api.serve_batch(decoder.ptrs,n,width,POLICIES.index(policy),stop,
              limits.data_ptr(),kv.data_ptr(),y.data_ptr(),out.data_ptr(),lengths.data_ptr(),finish.data_ptr())
    elapsed = perf_counter_ns()-start
    assert ticks>=0 and T.all((lengths>=1)&(lengths<=limits))
    assert T.equal(out>=0,T.arange(32)[None,:]<lengths[:,None])
    assert int(finish.max())==ticks
    return elapsed,ticks,out,lengths,finish


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,rows = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','start','width','policy','request','limit','ticks','finish','flips'])
        for seed in (116,117,118):
            decoder = Decoder(api,seed)
            for start in (0,100,200,300):
                batch = rows[start:start+35]
                kv,y = prepare(decoder,batch)
                refs = [decoder.run(row[None,:],'greedy','fused')[1] for row in batch]
                limits = T.tensor([1,32,2]+list(range(1,33)),dtype=T.int32)
                for width in (4,8):
                    for p in POLICIES:
                        _,ticks,out,lens,finish = serve(decoder,kv.clone(),y,limits,width,p)
                        assert T.equal(lens,limits)
                        for j,k in enumerate(limits.tolist()):
                            flips = sum(a!=b for a,b in zip(out[j,:k].tolist(),refs[j]))
                            writer.writerow([seed,start,width,p,j,k,ticks,int(finish[j]),flips])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_refill(tmp))
