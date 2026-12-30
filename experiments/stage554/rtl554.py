"""Check mode changes for long phases and job-by-job interleaving."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage551'))
from phase551 import trial, reversible, once, PAIRS, POLICIES
from check526 import T, Decoder, build, corpus, operands, frozen, memory, simulate, events, TB


def design(codes,d,m):
    return once(codes,d,'16') if m=='once' else reversible(codes,d,m)


def cases():
    with (ROOT.parent/'stage553'/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for m in POLICIES:
        for k in PAIRS:
            for span in (1,16):
                group = [r for r in rows if (r['policy'],r['pair'],int(r['span']))==(m,k,span)]
                best = max(group,key=lambda r: (int(r['closed']),int(r['cycles'])))
                yield m,span,k,int(best['seed']),int(best['closed'])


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
        out.writerow('policy span pair seed cycles jobs closed'.split())
        for m,t,k,s,count in cases():
            trace,caps = trial(m,100,k,s,t)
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
