"""Warm prefill and pipeline timings with trace checks outside timing."""
from pathlib import Path
import sys
import tempfile
import csv
from time import perf_counter_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage391'))
from chunk391 import T,Decoder,compile_pages,corpus,run,profiles,bound,chunked,WIDTHS
from direct384 import differences


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage352')
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed block profile rep width ticks flips prefix_words y_words trace_words pre_ns total_ns'.split())
        for seed in (116,118):
            decoder=Decoder(api,seed)
            for block in range(2):
                batch=rows[64*block:64*block+64]
                for profile,limits in profiles(block):
                    if profile not in ('one','uniform'):
                        continue
                    caps=T.tensor(limits,dtype=T.int32)
                    size=bound(limits)
                    checks={}
                    for rep in range(-1,5):
                        k=max(rep,0)
                        for width in WIDTHS[k:]+WIDTHS[:k]:
                            start=perf_counter_ns()
                            pre,y=chunked(decoder,batch,width)
                            mid=perf_counter_ns()
                            pool=T.empty(12,size,24)
                            _,stats,out,trace=run(decoder,(None,pre,pool),y,caps,-1,8,size,8,rep<0)
                            end=perf_counter_ns()
                            if rep<0:
                                if width==64:
                                    p0,y0,t0,ref=pre,y,trace,out
                                checks[width]=differences(pre,p0),differences(y,y0),differences(trace,t0)
                            else:
                                w.writerow([seed,block,profile,rep,width,stats[0],int((out!=ref).sum()),
                                            *checks[width],mid-start,end-start])
                            del pre,y,pool
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_pages(tmp))
