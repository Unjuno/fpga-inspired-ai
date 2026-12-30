"""Compare direct interpolation and suffix ROM before invoking the neural expert."""
from pathlib import Path
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage569'))
from rom569 import T, ROM, Direct, V
from full568 import data, fit, split, policy


def main():
    base,_ = split()
    counts = fit(base)
    direct = Direct(counts)
    rom = ROM(counts)
    # Complete shorter keys with an unseen token to exercise every backoff depth.
    pad = next(i for i in range(V) if (i,) not in counts)
    probes = T.tensor([(pad,)*(4-len(k))+k for k in rom.index])
    assert all(rom.find(row)==i for i,row in enumerate(probes.tolist()))
    size = sum(a.nbytes for a in (rom.probs,rom.top,rom.winner,rom.seen))
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain stage policy n entries bytes error changed'.split())
        for d,x in ((0,probes),(329,data(329)[:,:4]),(364,data(364)[:,:4])):
            for st,key in ((564,'2'),(565,'8')):
                config = policy(st,key)
                error = changed = 0
                for b in x.split(256):
                    p,w = direct(b,config)
                    q,v = rom(b,config)
                    error = max(error,float((p-q).abs().max()))
                    changed += int((w!=v).sum())
                    q.zero_()
                    assert T.equal(rom(b,config)[0],p)
                assert error==0 and changed==0
                out.writerow([d,st,key,len(x),len(rom.index),size,error,changed])
                f.flush()


if __name__=='__main__':
    main()
