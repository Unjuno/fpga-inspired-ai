"""Search reversible one-level XOR networks with fixed reference bits."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage450'))
from code450 import T, Decoder, corpus, build, lanes, WIDTHS


def fit(w,x,limit):
    values = np.arange(1<<w)
    diff = x ^ np.r_[0,x[:-1]]
    parity = np.bitwise_count(values[:,None] & values) % 2
    cost = np.bincount(diff,minlength=len(values)) @ parity
    best = None
    for fixed in values:
        # Unchanged references can feed any target. No target feeds another.
        refs = values[((values & fixed)==values) & (np.bitwise_count(values)<limit)]
        masks = []
        for i in range(w):
            bit = 1<<i
            masks.append(bit if fixed & bit else int(bit | refs[cost[bit | refs].argmin()]))
        key = (int(cost[masks].sum()),sum(m.bit_count() for m in masks),masks)
        if best is None or key < best:
            best = key
    code = parity[:,best[2]] @ (1<<np.arange(w))
    assert np.array_equal(code[code],values)
    return code


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f, (ROOT/'maps.csv').open('w') as g:
        out = csv.writer(f,lineterminator='\n')
        maps = csv.writer(g,lineterminator='\n')
        out.writerow('seed block mode beats changes'.split())
        maps.writerow('seed mode lane codes'.split())
        for seed in (116,117,118):
            dec = Decoder(api,seed)
            calibration = lanes(dec,train,4)
            tests = {b:lanes(dec,test,b) for b in (0,2)}
            for limit in (2,3,4):
                mode = f'star{limit}'
                codes = [fit(w,x,limit) for w,x in zip(WIDTHS,calibration)]
                for i,c in enumerate(codes):
                    maps.writerow([seed,mode,i,bytes(c.astype('uint8')).hex()])
                for block,values in tests.items():
                    changes = 0
                    for c,x in zip(codes,values):
                        y = c[x]
                        assert np.array_equal(c[y],x)
                        changes += int(np.bitwise_count(y ^ np.r_[0,y[:-1]]).sum())
                    out.writerow([seed,block,mode,len(values[0]),changes])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
