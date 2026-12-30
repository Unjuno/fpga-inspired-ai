"""Compare dense and shared paged attention under identical admission."""
import csv
import ctypes as C
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage370'))
from refill370 import T,Decoder,build,corpus,prepare,serve
sys.path.insert(0,str(ROOT.parent/'stage374'))
from pages374 import replay,traces

LAYOUTS=('dense','linear','xor','lane')


def compile_pages(tmp):
    api=build(tmp,source=ROOT/'paged.cpp')
    p,i=C.c_void_p,C.c_int
    api.serve_batch.argtypes=[p,i,i,i,i,p,p,p,p,p,p]
    api.serve_batch.restype=i
    api.paged.argtypes=[p,i,i,i,i]+[p]*7
    api.paged.restype=i
    return api


def run(decoder,buffers,y,caps,stop,page,budget,layout,record):
    kv,compact,pool=buffers
    prefix=compact if layout else kv
    out=T.full((64,32),-1,dtype=T.int32)
    trace=T.zeros(64,31,96) if record else None
    stats=T.empty(3,dtype=T.int32)
    args=(decoder.ptrs,page,budget,layout,stop,caps.data_ptr(),prefix.data_ptr(),
          pool.data_ptr(),y.data_ptr(),out.data_ptr(),trace.data_ptr() if record else None,stats.data_ptr())
    start=perf_counter_ns()
    ticks=decoder.api.paged(*args)
    ns=perf_counter_ns()-start
    assert ticks>0
    return ns,[ticks,*stats.tolist()],out,trace


@T.inference_mode()
def main(api,timing):
    assert T.get_num_threads()==1
    decoder=Decoder(api,116)
    _,rows=corpus(ROOT.parent/'stage352')
    stage=379 if timing else 378
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('profile block page budget rep layout ticks blocked peak alloc flips diff_bits max_abs ns'.split())
        for (_,profile,block),lens,_ in traces():
            if timing and (profile not in ('32','spread','equal') or int(block)>1):
                continue
            start=int(block)*64
            kv,y=prepare(decoder,rows[start:start+64])
            compact=kv[:64,:,:,:,:64,:].contiguous()
            assert compact.numel()==64*12*64*24
            stop=int(profile) if profile.isdigit() else -1
            caps=T.tensor([32]*64 if stop>=0 else lens,dtype=T.int32)
            _,_,ref,lengths,_=serve(decoder,kv,y,caps,8,'refill',stop)
            assert lengths.tolist()==lens
            for page in ((8,) if timing else (4,8,16)):
                for budget in (128,256):
                    expected=list(replay(lens,page,budget,'grow')[:4])
                    pool=T.full((12,budget,24),float('nan'))
                    for rep in (range(-1,4) if timing else (0,)):
                        for j in range(4):
                            layout=(j+rep)%4
                            ns,stats,out,trace=run(decoder,(kv,compact,pool),y,caps,stop,
                                                   page,budget,layout,not timing)
                            assert stats==expected,(stats,expected)
                            flips=int((out!=ref).sum())
                            if rep<0:
                                continue
                            diff=maximum=''
                            if not timing:
                                assert T.isfinite(trace).all()
                                if layout==0:
                                    dense=trace
                                diff=int((trace.view(T.int32)!=dense.view(T.int32)).sum())
                                maximum=float((trace-dense).abs().max())
                            w.writerow([profile,block,page,budget,rep,LAYOUTS[layout],*stats,
                                        flips,diff,maximum,ns])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        api=compile_pages(tmp)
        main(api,False)
        main(api,True)
