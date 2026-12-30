"""Verify routed-clock stimulus at shortest and longest latency settings."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage537'))
from hold537 import routes, trial, design, SKEWS, MODES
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
        out.writerow('policy placement mhz tail_ns skew seed cycles jobs released'.split())
        for m,p,h in routes():
            if m not in MODES or p not in (7,12):
                continue
            src = design(codes,16,m)
            for t in (320,1280):
                for k in SKEWS:
                    trace,stats = trial(m,h,t,k,99,4)
                    tb = TB.replace('accepted=grant;',f'''if(dut.released!==((i>={stats[4]}) && ({stats[4]}!=0)))
            $fatal(1,"release %d",i);
        accepted=grant;''')
                    assert 'dut.released' in tb
                    np.savetxt(path/'events.hex',list(events(trace)),fmt='%012x')
                    simulate(path,src,tb.replace('TICKS',str(len(trace))).replace('WIDTH','4'))
                    out.writerow([m,p,h,t,k,99,len(trace),64,stats[4]])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
