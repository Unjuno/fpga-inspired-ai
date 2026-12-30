"""Use original padded kernels for known full waves and compact otherwise."""
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter_ns
from concurrent.futures import ThreadPoolExecutor
import tempfile
import csv
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage435'))
from pipeline435 import T,Decoder,compile_gate,corpus,cases,differences,build,stream


def choose(limits,stop,width):
    if stop>=0:
        return 'exact'
    for start in range(0,len(limits),width):
        group=limits[start:start+width]
        if any(n!=group[0] for n in group):
            return 'exact'
    return 'original'


@T.inference_mode()
def main(base,gate,executor):
    assert T.get_num_threads()==1
    decoder=Decoder(base,116)
    _,rows=corpus(ROOT.parent/'stage352')
    variants=['original','exact','switch']
    api={'original':base,'exact':SimpleNamespace(paged_chunk=lambda *args:gate.gated_chunk(*args,2,None))}
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('block profile width workers rep mode selected flips words ticks total_ns'.split())
        for block in range(4,8):
            batch=rows[block*64:block*64+64]
            assert len(batch)==64
            for name,caps,stop in cases(block):
                for width,workers,policy in ((8,2,'queue'),(16,4,'stripe')):
                    checks={}
                    for rep in range(-1,3):
                        k=max(0,rep)
                        for mode in variants[k:]+variants[:k]:
                            start=perf_counter_ns()
                            chosen=choose(caps.tolist(),stop,width) if mode=='switch' else mode
                            decoder.api=api[chosen]
                            out,trace,stats=stream(executor,decoder,batch,caps,stop,width,policy,rep<0,workers=workers)
                            ns=perf_counter_ns()-start
                            if rep<0:
                                if mode=='original':
                                    ref,t0=out,trace
                                checks[mode]=differences(trace,t0)
                            else:
                                w.writerow([block,name,width,workers,rep,mode,chosen,int((out!=ref).sum()),
                                            checks[mode],stats[0],ns])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, ThreadPoolExecutor(3) as pool:
        main(build(a),compile_gate(b),pool)
