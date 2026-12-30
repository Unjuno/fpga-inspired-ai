"""Limit successor reduction to K selected endpoints after quorum gating."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage250'))
from shift_match import ShiftMatch,both,evaluate,rank,report


def select(levels):
    for bits in reversed(levels[2:]):
        if bits & (bits-1):
            return bits
    return levels[1]


class Bounded(ShiftMatch):
    def __init__(self,prompt,mode):
        self.direction = mode[0]
        self.width = int(mode[1:])
        super().__init__(prompt,6)

    def pair(self):
        bits = select(self.levels)
        keep = 0
        for _ in range(self.width):
            if not bits:
                break
            bit = bits & -bits if self.direction=='o' else 1<<(bits.bit_length()-1)
            keep |= bit
            bits ^= bit
        return self.reduce_mask(keep)


if __name__=='__main__':
    modes = ('n1','n2','n3','n4','n8','n62','o1','o2','o4')
    if len(sys.argv)>1:
        evaluate(int(sys.argv[1]),ROOT,modes,Bounded,rank=rank,dataset=both)
    else:
        report(ROOT,len(modes),643)
