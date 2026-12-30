"""Write transposed keys directly through the PyTorch cache view."""
import csv
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage381'))
from prefix381 import T,Decoder,prepare,pack,compile_pages,corpus,run,serve,replay
from refill370 import backbone


def direct(decoder,rows):
    pre=T.empty(64,3,2,2,64,24)
    keys=pre[:,:,0].view(64,3,2,24,64).transpose(-1,-2)
    state=[(keys[:,i],pre[:,i,1]) for i in range(3)]
    y=backbone(decoder.args[0],rows[:,:64],state)
    return pre,y.contiguous()


def differences(a,b):
    assert T.isfinite(a).all() and T.isfinite(b).all()
    return int((a.view(T.int32)!=b.view(T.int32)).sum())


CASES=((4,-1),(16,-1),(32,-1),(32,32))
POLICIES=('dense','pack','direct','sized','guard')


def config(policy,cap):
    budget=0 if policy=='dense' else 128 if policy in ('pack','direct') else 64*((cap+6)//8)
    return budget,7 if policy=='guard' else 6


def pipeline(decoder,batch,caps,stop,policy,budget,layout):
    if policy in ('pack','dense'):
        kv,y=prepare(decoder,batch)
        if policy=='dense':
            ns,ticks,out,_,_=serve(decoder,kv,y,caps,8,'refill',stop)
            return ns,[ticks,0],out
        pre=pack(kv,True)
    else:
        pre,y=direct(decoder,batch)
    pool=T.empty(12,budget,24)
    ns,stats,out,_=run(decoder,(None,pre,pool),y,caps,stop,8,budget,layout,False)
    return ns,stats[:2],out


@T.inference_mode()
def main(api,timing):
    assert T.get_num_threads()==1
    stage=385 if timing else 384
    _,rows=corpus(ROOT.parent/'stage364')
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed block cap stop rep policy budget steps ticks blocked flips prefix_words y_words trace_words decode_ns total_ns'.split())
        for seed in ((117,118) if timing else (116,117,118)):
            decoder=Decoder(api,seed)
            for block in range(3):
                batch=rows[64*block:64*block+64]
                kv,y=prepare(decoder,batch)
                packed=pack(kv,True)
                pre,hidden=direct(decoder,batch)
                dp,dy=differences(pre,packed),differences(hidden,y)
                for cap,stop in CASES:
                    caps=T.full((64,),cap,dtype=T.int32)
                    _,base,ref,lens,_=serve(decoder,kv,y,caps,8,'refill',stop)
                    expected={}
                    for policy in POLICIES:
                        b,v=config(policy,cap)
                        expected[policy]=[base,0] if not b else list(replay(lens.tolist(),8,b,'grow',
                                            max_length=cap if v==7 else 32)[:2])
                    for rep in (range(-1,5) if timing else [0]):
                        for policy in POLICIES[rep:]+POLICIES[:rep]:
                            b,v=config(policy,cap)
                            dt=''
                            if timing:
                                start=perf_counter_ns()
                                ns,stats,out=pipeline(decoder,batch,caps,stop,policy,b,v)
                                elapsed=perf_counter_ns()-start
                            else:
                                prefix,z=(packed,y) if policy in ('dense','pack') else (pre,hidden)
                                pool=T.full((12,b or 256,24),float('nan'))
                                ns,stats,out,trace=run(decoder,(kv,prefix,pool),z,caps,stop,8,b or 256,
                                                       v if b else 0,True)
                                stats=stats[:2]
                                if not b:
                                    baseline=trace
                                dt=differences(trace,baseline)
                                elapsed=''
                            assert stats==expected[policy],(policy,stats,expected[policy])
                            if rep>=0:
                                w.writerow([seed,block,cap,stop,rep,policy,b,int(lens.sum())-64,*stats,
                                            int((out!=ref).sum()),dp,dy,dt,ns,elapsed])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        api=compile_pages(tmp)
        main(api,False)
        main(api,True)
