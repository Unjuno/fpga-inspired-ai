"""Replay the most locked exceptions per delay and skew cell."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage546'))
from recover546 import trial, design, SKEWS, MODES
from check526 import T, Decoder, build, corpus, operands, frozen, memory, simulate, events, TB


def cases():
    with (ROOT.parent/'stage546'/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for m in MODES:
        for t in (320,640,960,1280):
            for k in SKEWS:
                group = [r for r in rows if (r['policy'],r['tail_ns'],r['skew'])==(m,str(t),k)]
                best = max(group,key=lambda r: (int(r['exceptions']),int(r['stalled'])))
                yield m,t,k,int(best['seed']),int(best['exceptions'])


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
        out.writerow('policy tail_ns skew seed cycles jobs exceptions'.split())
        for m,t,k,s,count in cases():
            trace,caps = trial(m,100,t,k,s)
            np.savetxt(path/'events.hex',list(events(trace)),fmt='%012x')
            np.savetxt(path/'mode.hex',[int(c>3) for c in caps],fmt='%x')
            tb = TB.replace('integer i,done=0;', '''integer i,done=0;
reg modes[0:TICKS-1];
initial $readmemh("mode.hex",modes);''')
            tb = tb.replace('accepted=grant;', '''if(dut.released!==modes[i]) $fatal(1,"mode %d",i);
        accepted=grant;''')
            assert 'reg modes' in tb and 'dut.released' in tb
            simulate(path,design(codes,16,m),tb.replace('TICKS',str(len(trace))).replace('WIDTH','4'))
            out.writerow([m,t,k,s,len(trace),64,count])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
