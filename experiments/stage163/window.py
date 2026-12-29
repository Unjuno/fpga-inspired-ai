"""Bound the number of simultaneous output waves under per-bank progress."""
from pathlib import Path
import csv
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage162'))
from broadcast import greedy,read_head


def simulate(tiles,ports,depth):
    # Each bank writes a separate slot for its part of an output wave.
    ready = np.zeros(24,dtype=int)
    retire = []
    slots = np.empty((depth,24,tiles.shape[1]),dtype=int)
    for i,tile in enumerate(tiles):
        start = np.maximum(ready,retire[i-depth] if i>=depth else 0)
        for bank,requests in enumerate(tile.T):
            ids,indices = np.unique(requests,return_inverse=True)
            ready[bank] = start[bank]+(len(ids)+ports-1)//ports
            for j in range(0,len(ids),ports):
                for t in range(j,min(j+ports,len(ids))):
                    slots[i%depth,bank,indices==t] = ids[t]
        assert np.array_equal(slots[i%depth].T,tile)
        retire.append(int(ready.max()))
    return retire[-1]


def main():
    ids = read_head()[2].T.numpy()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('width order ports depth cycles buffer_bits'.split())
        for width in (8,16,32):
            for name,order in [('original',np.arange(2048)),('greedy',greedy(ids,width))]:
                tiles = ids[order].reshape(-1,width,24)
                for ports in (1,2):
                    for depth in (1,2,4,8,16,len(tiles)):
                        cycles = simulate(tiles,ports,depth)
                        out.writerow([width,name,ports,depth,cycles,24*width*depth*15])
                f.flush()


if __name__=='__main__':
    main()
