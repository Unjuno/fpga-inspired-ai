"""Multiple constant multiplication by sharing odd factors per output tile."""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'stage38'))
import digits
import numpy as np


def analyze(q, tile, cost, normalize):
    mag = np.abs(q)
    low = mag & -mag
    scale = np.maximum(low, 1) if normalize else np.ones_like(q)
    key = mag // scale
    # Reconstruct each signed product from shared shifted partial products.
    x = np.random.default_rng(39).integers(-128,128,size=q.shape[1])
    table = np.zeros((128,len(x)),dtype=np.int64)
    for i in range(1,128):
        for term in digits.recode(i, True):
            table[i] += x*term
    actual = (table[key,np.arange(len(x))]*scale*np.sign(q)).sum(1)
    np.testing.assert_array_equal(actual, q@x)
    accumulation = np.maximum((q!=0).sum(1)-1,0).sum()
    fanout = partial = 0
    for start in range(0,len(q),tile):
        block = key[start:start+tile]
        counts = np.bincount((block+128*np.arange(q.shape[1])).ravel(),
                             minlength=128*q.shape[1]).reshape(-1,128)
        partial += ((counts>0)*cost).sum()
        fanout = max(fanout, counts[:,cost>0].max())
    return accumulation, partial, fanout


def main():
    model = digits.trial.make('A',34101,'eager')
    with (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('limit tile normalize layer accumulation partial fanout'.split())
        for limit in (0,2):
            mapping,counts = digits.table(8,True,limit)
            cost = (counts-1).clamp_min(0).numpy()
            for name,p in model.named_parameters():
                if not name.startswith('blocks.') or p.ndim != 2:
                    continue
                q = digits.quant(p.detach(),8,mapping)[0].numpy()
                for tile in (1,4,16,64,384):
                    for normalize in (0,1):
                        writer.writerow([limit,tile,normalize,name,*analyze(q,tile,cost,normalize)])


if __name__ == '__main__':
    main()
