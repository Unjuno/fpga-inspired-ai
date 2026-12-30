"""Reuse a single layer of standard-stride key storage across blocks."""
from pathlib import Path
import sys
import tempfile
import csv
from time import perf_counter_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage384'))
from direct384 import T,Decoder,prepare,pack,compile_pages,corpus,run,direct,differences,config


def scratch(decoder,rows):
    model=decoder.args[0]
    pre=T.empty(64,3,2,2,64,24)
    key=T.empty(64,2,64,24)
    h=model.emb(rows[:,:64])
    for i,block in enumerate(model.blocks):
        h=block(h,(key,pre[:,i,1]),0)
        pre[:,i,0].view(64,2,24,64).copy_(key.transpose(-1,-2))
    return pre,model.norm(h[:,-1]).contiguous()


def packed(decoder,rows):
    kv,y=prepare(decoder,rows)
    return pack(kv,True),y


def evaluate(decoder,rows,caps,budget,fn,record):
    begin=perf_counter_ns()
    pre,y=fn(decoder,rows)
    mid=perf_counter_ns()
    pool=T.empty(12,budget,24)
    ns,stats,out,trace=run(decoder,(None,pre,pool),y,caps,-1,8,budget,7,record)
    return mid-begin,perf_counter_ns()-begin,pre,y,out,trace,stats[0]


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage352')
    variants=[packed,direct,scratch]
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed block cap rep policy ticks flips prefix_words y_words trace_words y_max trace_max pre_ns total_ns'.split())
        for seed in (116,118):
            decoder=Decoder(api,seed)
            for block in range(4):
                batch=rows[64*block:64*block+64]
                for cap in (4,32):
                    caps=T.full((64,),cap,dtype=T.int32)
                    budget=config('guard',cap)[0]
                    checks={}
                    for rep in range(-1,3):
                        k=max(rep,0)
                        for fn in variants[k:]+variants[:k]:
                            pre_ns,ns,p,y,out,trace,ticks=evaluate(decoder,batch,caps,budget,fn,rep<0)
                            assert ticks==8*(cap-1)
                            if rep<0:
                                if fn==packed:
                                    p0,y0,ref,t0=p,y,out,trace
                                checks[fn]=[differences(p,p0),differences(y,y0),differences(trace,t0),
                                            float((y-y0).abs().max()),float((trace-t0).abs().max())]
                                continue
                            w.writerow([seed,block,cap,rep,fn.__name__,ticks,int((out!=ref).sum()),
                                        *checks[fn],pre_ns,ns])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_pages(tmp))
