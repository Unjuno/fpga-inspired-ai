"""Measure exact fallback with either score bound on Stage 364 states."""
from pathlib import Path
import csv
import sys
import tempfile
import ctypes as C
from time import perf_counter_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage442'))
from certificate442 import T,Decoder,corpus,pack,capture,project
from sparse439 import compile_api


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    p,i=C.c_void_p,C.c_int
    api.rollout.argtypes=[p,i]+[p]*6
    api.rollout.restype=None
    api.heads.argtypes=[p,i,i]+[p]*6
    api.heads.restype=None
    api.guarded.argtypes=[p,i,i,p,p,p,p]
    api.guarded.restype=i
    _,rows=corpus(ROOT.parent/'stage364')
    modes=['base','x1_range','x1_winner','x4_range','x4_winner']
    with (ROOT/'raw.csv').open('w') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('seed block rep mode positions certified flips ns'.split())
        for seed in (116,117,118):
            dec=Decoder(api,seed)
            w,masks=pack(dec)
            bounds=T.stack([w.amin(1),w.amax(1)],dim=1).contiguous()
            for block in range(4):
                y=capture(dec,rows,block)
                _,_,ref,_=project(dec,'base',y,w,masks)
                out=T.empty_like(ref)
                for rep in range(-1,5):
                    for mode in modes[rep:]+modes[:rep]:
                        args=(dec.ptrs,modes.index(mode),len(y),y.data_ptr(),w.data_ptr(),
                              bounds.data_ptr(),out.data_ptr())
                        start=perf_counter_ns()
                        hits=api.guarded(*args)
                        ns=perf_counter_ns()-start
                        if rep>=0:
                            wr.writerow([seed,block,rep,mode,len(y),hits,int((out!=ref).sum()),ns])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_api(tmp,ROOT/'guard.cpp'))
