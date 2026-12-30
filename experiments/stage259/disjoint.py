"""Greedy interval scheduling before reducing successor IDs."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage250'))
from shift_match import ShiftMatch,both,evaluate,rank,report


def pack(mask,gap,latest):
    chosen = 0
    while mask:
        if latest:
            bit = 1<<(mask.bit_length()-1)
            mask &= (bit>>(gap-1))-1 if bit.bit_length()>=gap else 0
        else:
            bit = mask & -mask
            mask &= -(bit<<gap)
        chosen |= bit
    return chosen


class Disjoint(ShiftMatch):
    def __init__(self,prompt,mode):
        self.direction,self.scope = mode.split('_')
        super().__init__(prompt,6)

    def pair(self):
        for size in range(6,1,-1):
            mask = self.levels[size-1]
            if not mask:
                continue
            gap = size+int(self.scope=='transition')
            if size>2 and mask.bit_length()-(mask & -mask).bit_length()<gap:
                continue
            if self.direction!='all' and (size>2 or self.scope!='long'):
                mask = pack(mask,gap,self.direction=='new')
            return self.reduce_mask(mask)
        return -1,0,-1,0


if __name__=='__main__':
    modes = ('all_context','old_long','new_long','old_context','new_context',
             'all_transition','old_transition','new_transition')
    if len(sys.argv)>1:
        evaluate(int(sys.argv[1]),ROOT,modes,Disjoint,rank=rank,dataset=both)
    else:
        report(ROOT,len(modes),643)
