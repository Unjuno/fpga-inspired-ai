"""Retest the bounded scratch implementation and cap-aware allocator together."""
import csv
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns
from statistics import median
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage386'))
from scratch386 import T,Decoder,compile_pages,corpus,scratch,run,config
from direct384 import pipeline,CASES


def candidate(decoder,batch,caps,stop,budget):
    pre,y=scratch(decoder,batch)
    pool=T.empty(12,budget,24)
    ns,stats,out,_=run(decoder,(None,pre,pool),y,caps,stop,8,budget,7,False)
    return ns,stats[:2],out


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage364')
    policies=['dense','pack','combined']
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed block cap stop rep policy budget ticks blocked flips decode_ns total_ns'.split())
        for seed in (117,118):
            decoder=Decoder(api,seed)
            for block in range(3):
                batch=rows[64*block:64*block+64]
                for cap,stop in CASES:
                    caps=T.full((64,),cap,dtype=T.int32)
                    for rep in range(-1,3):
                        k=max(rep,0)
                        for policy in policies[k:]+policies[:k]:
                            b,v=config(policy,cap)
                            start=perf_counter_ns()
                            if policy=='combined':
                                ns,stats,out=candidate(decoder,batch,caps,stop,b)
                            else:
                                ns,stats,out=pipeline(decoder,batch,caps,stop,policy,b,v)
                            elapsed=perf_counter_ns()-start
                            if rep<0:
                                if policy=='dense':
                                    ref=out
                                continue
                            w.writerow([seed,block,cap,stop,rep,policy,b,*stats,int((out!=ref).sum()),ns,elapsed])
                f.flush()


def report():
    with (ROOT/'raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    for cap,stop in CASES:
        group={(r['seed'],r['block'],r['rep'],r['policy']):int(r['total_ns']) for r in rows
               if int(r['cap'])==cap and int(r['stop'])==stop}
        for base in ('dense','pack'):
            ratios=[n/group[key[:-1]+(base,)] for key,n in group.items() if key[-1]=='combined']
            print(cap,stop,base,round(median(ratios),4),sum(r<1 for r in ratios),len(ratios))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_pages(tmp))
    report()
