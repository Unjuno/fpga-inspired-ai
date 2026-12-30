"""Verify routed-clock stimulus at shortest and longest latency settings."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage531'))
from time531 import routes, trace_for, design, SKEWS
from check526 import T, Decoder, build, corpus, operands, frozen, memory, simulate, events, TB


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(build(path),116)
    order,codes = frozen(116,operands(dec,train,4))
    memory(path,dec,order,test)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('policy placement mhz tail_ns skew seed cycles jobs'.split())
        for m,p,h in routes():
            if p not in (7,12):
                continue
            src = design(codes,m)
            for t in (320,1280):
                for k in SKEWS:
                    trace = trace_for(m,h,t,k,83)
                    np.savetxt(path/'events.hex',list(events(trace)),fmt='%012x')
                    simulate(path,src,TB.replace('TICKS',str(len(trace))).replace('WIDTH','4'))
                    out.writerow([m,p,h,t,k,83,len(trace),64])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
