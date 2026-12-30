"""Check arming and release edges on both startup patterns."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage541'))
from start541 import trial, design, SKEWS, MODES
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
        out.writerow('policy stress tail_ns skew seed cycles jobs released armed'.split())
        for m in MODES:
            src = design(codes,16,m)
            for t in (320,1280):
                for k,stress in ((k,z) for k in SKEWS for z in (0,1)):
                    trace,stats = trial(m,100,t,k,99,stress)
                    signal = 4 if m.startswith('response') else 7
                    armed = next(i+1 for i,r in enumerate(trace) if r[signal])
                    tb = TB.replace('accepted=grant;',f'''if(dut.armed!==(i>={armed})) $fatal(1,"armed %d",i);
        if(dut.released!==((i>={stats[4]}) && ({stats[4]}!=0)))
            $fatal(1,"release %d",i);
        accepted=grant;''')
                    assert 'dut.released' in tb
                    np.savetxt(path/'events.hex',list(events(trace)),fmt='%012x')
                    simulate(path,src,tb.replace('TICKS',str(len(trace))).replace('WIDTH','4'))
                    out.writerow([m,stress,t,k,99,len(trace),64,stats[4],armed])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
