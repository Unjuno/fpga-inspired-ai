"""Compare pair barriers, independent stripes and a work-conserving queue."""
from pathlib import Path
import sys
import csv
import tempfile
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage393'))
from stream393 import T,Decoder,build,corpus,stream,cases,differences


@T.inference_mode()
def main(api,executor):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage364')
    decoder=Decoder(api,117)
    policies=['dual','stripe','queue']
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('block profile width rep policy flips words ticks first_ns total_ns overlap_ns'.split())
        for block in range(3):
            batch=rows[64*block:64*block+64]
            for name,caps,stop in cases(block):
                if name not in ('uniform','one','long','stop'):
                    continue
                ref,t0,_=stream(executor,decoder,batch,caps,stop,16,'bulk',True)
                for width in (8,16):
                    checks={}
                    for rep in range(-1,3):
                        for p in policies[rep:]+policies[:rep]:
                            out,trace,stats=stream(executor,decoder,batch,caps,stop,width,p,rep<0)
                            if rep<0:
                                checks[p]=differences(trace,t0)
                            else:
                                w.writerow([block,name,width,rep,p,int((out!=ref).sum()),checks[p],*stats])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as executor:
        main(build(tmp),executor)
