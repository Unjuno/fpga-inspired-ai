"""Check exact fallback under feedback on separate prompt windows."""
from pathlib import Path
import csv
import sys
import tempfile
import ctypes as C
from time import perf_counter_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage439'))
from sparse439 import T,Decoder,corpus,pack,backbone,compile_api


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    p,i=C.c_void_p,C.c_int
    api.exact_rollout.argtypes=[p,i]+[p]*5
    api.exact_rollout.restype=i
    _,rows=corpus(ROOT.parent/'stage352')
    modes=['base','x1_winner','x4_winner']
    with (ROOT/'raw.csv').open('w') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('seed window rep mode certified flips ns'.split())
        for seed in (116,117,118):
            dec=Decoder(api,seed)
            w,_=pack(dec)
            bounds=T.stack([w.amin(1),w.amax(1)],dim=1).contiguous()
            for idx in range(320,384):
                batch=rows[idx:idx+1]
                ref=T.tensor(dec.run(batch,'greedy','fused')[1])
                y=backbone(dec.args[0],batch[:,:64],dec.step.state).contiguous()
                for rep in range(-1,3):
                    for name in modes[rep:]+modes[:rep]:
                        out=T.empty(32,dtype=T.int32)
                        hidden=y.clone()
                        args=(dec.ptrs,2*modes.index(name),hidden.data_ptr(),dec.step.kv.data_ptr(),
                              w.data_ptr(),bounds.data_ptr(),out.data_ptr())
                        start=perf_counter_ns()
                        hits=api.exact_rollout(*args)
                        ns=perf_counter_ns()-start
                        if rep>=0:
                            wr.writerow([seed,idx,rep,name,hits,int((ref!=out).sum()),ns])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_api(tmp,ROOT/'live.cpp'))
