"""Compare against a separately built unmodified padded execution path."""
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import csv
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage433'))
from gate433 import T,Decoder,compile_gate,corpus,cases,differences
from stream393 import build,stream


@T.inference_mode()
def main(base,gate,executor):
    assert T.get_num_threads()==1
    decoder=Decoder(base,118)
    _,rows=corpus(ROOT.parent/'stage364')
    variants=['original','round','exact','tile']
    api={'original':base}
    for mode,name in enumerate(variants[1:],1):
        api[name]=SimpleNamespace(paged_chunk=lambda *args,m=mode:gate.gated_chunk(*args,m,None))
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('block profile width workers rep mode flips words ticks first_ns total_ns'.split())
        for block in range(3):
            batch=rows[block*64:block*64+64]
            for name,caps,stop in cases(block):
                if name=='bypass':
                    continue
                for width,workers,policy in ((8,2,'queue'),(16,4,'stripe')):
                    checks={}
                    for rep in range(-1,4):
                        k=max(0,rep)
                        for mode in variants[k:]+variants[:k]:
                            decoder.api=api[mode]
                            out,trace,stats=stream(executor,decoder,batch,caps,stop,width,policy,rep<0,workers=workers)
                            if rep<0:
                                if mode=='original':
                                    ref,t0=out,trace
                                checks[mode]=differences(trace,t0)
                            else:
                                w.writerow([block,name,width,workers,rep,mode,int((out!=ref).sum()),
                                            checks[mode],*stats[:3]])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, ThreadPoolExecutor(3) as pool:
        main(build(a),compile_gate(b),pool)
