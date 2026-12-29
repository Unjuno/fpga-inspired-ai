"""Interleave fixed sparse rows, with optional activation broadcast."""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'stage40'))
import banks
import numpy as np


def schedule(q, width, broadcast):
    banks_count = 4
    rows, cols = q.shape
    tiles = q.reshape(-1,width,cols)
    requests = tiles != 0
    reads = requests.sum(1)
    demand = (reads>0).astype(int) if broadcast else reads
    loads = demand.reshape(len(tiles),-1,banks_count).sum(1)
    cycles = loads.max(1).sum()
    # Construct an explicit issue trace. Each bank has its own queue.
    x = np.random.default_rng(41).integers(-127,128,cols)
    for block, counts, budget in zip(tiles,demand,loads.max(1)):
        out = np.zeros(width)
        for bank in range(banks_count):
            addr = np.arange(bank,cols,banks_count)
            queue = np.repeat(addr, counts[addr])
            assert len(queue) <= budget
            if broadcast:
                out += block[:,queue] @ x[queue]
            else:
                col, row = np.nonzero(block[:,addr].T)
                assert np.array_equal(addr[col],queue)
                np.add.at(out,row,block[row,queue]*x[queue])
        np.testing.assert_allclose(out,block@x,atol=1e-10)
    return cycles, demand.sum(), reads.max() if broadcast else 1


def main():
    m = banks.trial.make('A',34101,'eager')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('divisor width broadcast layer cycles reads fanout'.split())
        for name,p in m.named_parameters():
            if not name.startswith('blocks.') or p.ndim != 2:
                continue
            for divisor in (2,4,8):
                q = banks.prune(p.detach(),4,divisor,'cyclic',False)[0].double().numpy()
                expected = q.shape[0]*q.shape[1]//divisor
                assert np.count_nonzero(q)==expected
                for width in (1,2,4,8,16,32):
                    for broadcast in (False,True):
                        values = schedule(q,width,broadcast)
                        assert broadcast or values[1]==expected
                        out.writerow([divisor,width,int(broadcast),name,*values])


if __name__ == '__main__':
    main()
