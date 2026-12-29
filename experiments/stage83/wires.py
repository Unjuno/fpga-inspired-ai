"""Compare byte inversion on a fixed physical wire budget."""
from pathlib import Path
import sys
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage80'))
from bus import traces,encode


def transfer(x,wires,invert):
    lanes = wires//(8+int(invert))
    beats = (48+lanes-1)//lanes
    # Skip unused final-beat positions on each lane, retaining its state.
    plain = encoded = flags = comparisons = 0
    for lane in range(lanes):
        stream = x[:,:,lane::lanes].reshape(len(x),-1)
        d = np.bitwise_count(stream[:,1:]^stream[:,:-1])
        plain += int(d.sum())
        encoded += int(np.minimum(d,9-d).sum())
        flags += int((d>=5).sum())
        comparisons += d.size
    assert comparisons==x.size-len(x)*lanes
    return lanes,beats*x.shape[0]*x.shape[1],encoded if invert else plain,flags if invert else 0


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain layer kind mode wires invert lanes beats changes flags'.split())
        for domain,layer,kind,q,_ in traces():
            if domain=='cal':
                continue
            for mode in ('twos','gray'):
                x = encode(q,mode)
                for wires in (32,36,64,72,128,144):
                    for inv in (0,1):
                        out.writerow([domain,layer,kind,mode,wires,inv,*transfer(x,wires,inv)])


if __name__=='__main__':
    main()
