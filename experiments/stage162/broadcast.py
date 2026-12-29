"""Trace simultaneous codebook requests and multicast savings."""
from pathlib import Path
import csv
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage161'))
from integer import read_head


def greedy(ids,width):
    # Fix the first available row, then minimize new requests summed over blocks.
    free = np.ones(2048,dtype=bool)
    order = []
    for _ in range(2048//width):
        seen = np.zeros((24,16),dtype=bool)
        for j in range(width):
            score = seen[np.arange(24),ids].sum(1)
            score[~free] = -1
            i = int(score.argmax())
            free[i] = False
            order.append(i)
            seen[np.arange(24),ids[i]] = True
    return order


def main():
    ids = read_head()[2].T.numpy()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('width order ports requests distinct waves lockstep independent lower_bound'.split())
        for width in (4,8,16,32):
            orders = {'original':np.arange(2048),'greedy':greedy(ids,width),
                      'lex':np.lexsort(ids.T[::-1])}
            for mode,order in orders.items():
                assert sorted(order)==list(range(2048))
                tiles = ids[order].reshape(-1,width,24)
                unique = 1+(np.diff(np.sort(tiles,axis=1),axis=1)!=0).sum(1)
                for ports in (1,2,4):
                    cycles = (unique+ports-1)//ports
                    lock = int(cycles.max(1).sum())
                    independent = int(cycles.sum(0).max())
                    lower = (int(unique.sum())+24*ports-1)//(24*ports)
                    assert lower<=independent<=lock<=len(tiles)*((width+ports-1)//ports)
                    out.writerow([width,mode,ports,tiles.size,unique.sum(),len(tiles),lock,independent,lower])


if __name__=='__main__':
    main()
