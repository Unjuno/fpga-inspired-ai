"""Separate supporting occurrences to test overlap effects in repetitive prompts."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage250'))
from shift_match import ShiftMatch,both,evaluate,rank,report


class Spaced(ShiftMatch):
    def __init__(self,prompt,mode):
        depth,self.gap = mode.split('_')
        super().__init__(prompt,int(depth))

    def pair(self):
        for size in range(len(self.levels),2,-1):
            mask = self.levels[size-1]
            if not mask:
                continue
            span = mask.bit_length()-(mask & -mask).bit_length()
            minimum = size if self.gap=='context' else size+1 if self.gap=='transition' else int(self.gap)
            if span>=minimum:
                return self.reduce_mask(mask)
        return self.reduce_mask(self.levels[1])


if __name__=='__main__':
    modes = ('6_1','6_context','6_transition','6_16','32_1','32_context','32_transition','32_16')
    if len(sys.argv)>1:
        evaluate(int(sys.argv[1]),ROOT,modes,Spaced,rank=rank,dataset=both)
    else:
        report(ROOT,len(modes),643)
