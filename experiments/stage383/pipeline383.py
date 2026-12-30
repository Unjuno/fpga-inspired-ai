"""Include prefill, temporary storage and prefix conversion on Stage 364 prompts."""
import csv
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage381'))
from prefix381 import T,Decoder,prepare,pack,compile_pages,corpus,run,serve,replay


def pipeline(decoder,rows,caps,stop,v):
    kv,y=prepare(decoder,rows)
    if v==0:
        ns,ticks,out,_,_=serve(decoder,kv,y,caps,8,'refill',stop)
    else:
        pre=pack(kv,v==6)
        pool=T.empty(12,128,24)
        ns,stats,out,_=run(decoder,(kv,pre,pool),y,caps,stop,8,128,v,False)
        ticks=stats[0]
    return ns,ticks,out


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage364')
    variants=[0,3,6]
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed block cap stop rep variant steps ticks flips decode_ns total_ns'.split())
        for seed in (117,118):
            decoder=Decoder(api,seed)
            for block in range(3):
                batch=rows[64*block:64*block+64]
                for cap,stop in ((4,-1),(16,-1),(32,-1),(32,32)):
                    caps=T.full((64,),cap,dtype=T.int32)
                    _,base,ref=pipeline(decoder,batch,caps,stop,0)
                    lens=(ref>=0).sum(1).tolist()
                    expected=replay(lens,8,128,'grow')[0]
                    for rep in range(-1,6):
                        for v in variants[rep%3:]+variants[:rep%3]:
                            start=perf_counter_ns()
                            ns,ticks,out=pipeline(decoder,batch,caps,stop,v)
                            elapsed=perf_counter_ns()-start
                            assert ticks==(expected if v else base)
                            if rep>=0:
                                w.writerow([seed,block,cap,stop,rep,{0:'unlimited',3:'indexed',6:'simd'}[v],
                                            sum(lens)-64,ticks,int((out!=ref).sum()),ns,elapsed])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_pages(tmp))
