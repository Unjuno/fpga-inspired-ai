"""Greedy issue with one accumulator write per row per cycle."""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'stage40'))
import banks
import numpy as np


def simulate(mask, macs, fan):
    pending = {}
    for r,c in zip(*np.nonzero(mask)):
        pending.setdefault(int(c), []).append(int(r))
    served = np.zeros_like(mask)
    cycles = reads = peak = 0
    while pending:
        used = set()
        busy = set()
        # Prefer large consumer sets, then low addresses. Bypass blocked reads.
        for c in sorted(pending, key=lambda j: (-len(pending[j]), j)):
            if c%4 in busy:
                continue
            rows = pending[c]
            take = [r for r in rows if r not in used][:min(fan,macs-len(used))]
            if not take:
                continue
            busy.add(c%4)
            reads += 1
            peak = max(peak,len(take))
            for r in take:
                assert r not in used and not served[r,c] and mask[r,c]
                served[r,c] = True
                used.add(r)
                rows.remove(r)
            if not rows:
                del pending[c]
            if len(used)==macs or len(busy)==4:
                break
        assert 0<len(used)<=macs and 0<len(busy)<=4
        cycles += 1
    assert np.array_equal(served,mask) and peak<=fan
    required = (mask.sum(0)+fan-1)//fan
    lower = max(mask.sum(1).max(), (mask.sum()+macs-1)//macs,
                required.reshape(-1,4).sum(0).max())
    assert cycles>=lower
    return cycles, reads, peak, lower


def main():
    m = banks.trial.make('A',34101,'eager')
    with (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('divisor width macs fan layer cycles reads peak lower'.split())
        for name,p in m.named_parameters():
            if not name.startswith('blocks.') or p.ndim!=2:
                continue
            for divisor in (2,4,8):
                mask = banks.prune(p.detach(),4,divisor,'cyclic',False)[0].numpy()!=0
                for width in (8,32):
                    for macs in (4,8,16):
                        for fan in (1,2,4,8):
                            tiles = mask.reshape(-1,width,mask.shape[1])
                            a = np.array([simulate(tile,macs,fan) for tile in tiles])
                            writer.writerow([divisor,width,macs,fan,name,a[:,0].sum(),
                                             a[:,1].sum(),a[:,2].max(),a[:,3].sum()])


if __name__ == '__main__':
    main()
