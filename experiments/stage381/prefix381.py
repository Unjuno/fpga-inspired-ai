"""Compare split prefix loops, paired GQA heads and position SIMD."""
import csv
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage378'))
from run378 import T,Decoder,compile_pages,prepare,corpus,run,serve,replay,traces

NAMES={0:'dense',3:'indexed',4:'split',5:'paired',6:'simd'}


def pack(kv,transpose):
    pre=kv[:64,:,:,:,:64,:]
    if not transpose:
        return pre.contiguous()
    packed=T.empty(pre.shape,dtype=pre.dtype)
    packed[:,:,0].view(64,3,2,24,64).copy_(pre[:,:,0].transpose(-1,-2))
    packed[:,:,1].copy_(pre[:,:,1])
    return packed


@T.inference_mode()
def measure(api,timing):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage352')
    stage=382 if timing else 381
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed profile block page budget rep variant steps ticks flips words max_abs pack_ns ns'.split())
        for seed in ([116] if timing else [116,117,118]):
            decoder=Decoder(api,seed)
            for (_,profile,block),lens,_ in traces():
                if profile not in ('equal','spread','32') or (not timing and int(block)>0):
                    continue
                start=int(block)*64
                kv,y=prepare(decoder,rows[start:start+64])
                stop=32 if profile=='32' else -1
                caps=T.tensor([32]*64 if stop==32 else lens,dtype=T.int32)
                _,_,ref,lengths,_=serve(decoder,kv,y,caps,8,'refill',stop)
                for page in ([8] if timing else [4,8,16]):
                    for budget in (128,256):
                        expected=list(replay(lengths.tolist(),page,budget,'grow')[:4])
                        pool=T.empty(12,budget,24)
                        variants=list(NAMES)
                        for rep in (range(-1,5) if timing else [0]):
                            for v in variants[rep:]+variants[:rep]:
                                pool.fill_(float('nan'))
                                begin=perf_counter_ns()
                                pre=pack(kv,v==6) if v else None
                                pack_ns=perf_counter_ns()-begin if v else 0
                                ns,stats,out,trace=run(decoder,(kv,pre,pool),y,caps,stop,page,budget,v,not timing)
                                del pre
                                assert stats==expected
                                if rep<0:
                                    continue
                                words=maximum=''
                                if not timing:
                                    assert T.isfinite(trace).all()
                                    if v==0:
                                        dense=trace
                                    words=int((trace.view(T.int32)!=dense.view(T.int32)).sum())
                                    maximum=float((trace-dense).abs().max())
                                w.writerow([seed,profile,block,page,budget,rep,NAMES[v],
                                            int(lengths.sum())-64,stats[0],int((ref!=out).sum()),
                                            words,maximum,pack_ns,ns])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        api=compile_pages(tmp)
        measure(api,False)
        measure(api,True)
