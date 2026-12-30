"""Move a fixed number of long reads between flows with matched randomness."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np
from statistics import median

ROOT = Path(__file__).resolve().parent
for n in (512,497):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from terms512 import design, run
from model497 import model
from rtl498 import (T, Decoder, build, corpus, operands, frozen, memory, simulate,
                    events, TB, design as fifo)
from verify510 import design as single


def delays(seed,skew):
    # Sample sixteen distinct local offsets, one late read per corresponding pair.
    offsets = np.random.default_rng(seed).choice(128,16,replace=False)
    flows = np.arange(16)%2 if skew=='even' else np.full(16,int(skew))
    delay = np.full(256,3)
    delay[(offsets//4)*8+flows*4+offsets%4] = 64
    return delay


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
        out.writerow('skew seed policy cycles last0 last1 gap0 gap1'.split())
        for skew in ('even','0','1'):
            for seed in range(51,59):
                delay = delays(seed,skew)
                for m in ('fifo','first','rotate','sticky'):
                    if m=='fifo':
                        trace,_ = model(16,'tail',seed,delay_override=delay)
                        src = fifo(codes,16)
                    else:
                        trace,_ = run(16,'tail',seed,m,delay_override=delay)
                        src = (single if m=='first' else design)(codes,16,m)
                    times = [[t for t,r in enumerate(trace) if r[-1]>=0 and r[-1]//512==i]
                             for i in (0,1)]
                    assert all(len(v)==32 for v in times)
                    np.savetxt(path/'events.hex',list(events(trace)),fmt='%012x')
                    simulate(path,src,TB.replace('TICKS',str(len(trace))).replace('WIDTH','4'))
                    out.writerow([skew,seed,m,len(trace),*(v[-1]+1 for v in times),
                                  *(int(np.diff(v).max()) for v in times)])
                f.flush()
    with (ROOT/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for skew in ('even','0','1'):
        for m in ('fifo','first','rotate','sticky'):
            g = [r for r in rows if r['skew']==skew and r['policy']==m]
            print(skew,m,*(median(int(r[k]) for r in g) for k in ('cycles','gap0','gap1')))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
