"""Change decode group boundaries and optionally sort by declared cap."""
from pathlib import Path
import csv
import sys
import tempfile
from time import perf_counter_ns as now
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage393'))
from stream393 import T,Decoder,build,corpus,stream,cases


@T.inference_mode()
def main(api,executor):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage364')
    decoder=Decoder(api,117)
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('block profile rep width order ticks flips total_ns'.split())
        choices=[(width,order) for width in (8,16,32) for order in ('fifo','sorted')]
        for block in range(3):
            batch=rows[64*block:64*block+64]
            for name,caps,stop in cases(block):
                if name not in ('uniform','one','long'):
                    continue
                ref=stream(executor,decoder,batch,caps,stop,16,'bulk')[0]
                for rep in range(-1,len(choices)):
                    for width,order in choices[rep:]+choices[:rep]:
                        start=now()
                        if order=='sorted':
                            perm=T.argsort(caps,descending=True,stable=True)
                            src,limits=batch[perm],caps[perm]
                        else:
                            src,limits=batch,caps
                        out,_,stats=stream(executor,decoder,src,limits,stop,width,'pingpong')
                        if order=='sorted':
                            out=out[T.argsort(perm)]
                        ns=now()-start
                        if rep>=0:
                            w.writerow([block,name,rep,width,order,stats[0],int((out!=ref).sum()),ns])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as executor:
        main(build(tmp),executor)
