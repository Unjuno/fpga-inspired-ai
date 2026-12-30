"""Use endpoint population to qualify long matches before priority selection."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage250'))
from shift_match import ShiftMatch,both,evaluate,rank,report


class Quorum(ShiftMatch):
    def __init__(self,prompt,mode):
        depth,self.threshold = map(int,mode.split('_'))
        super().__init__(prompt,depth)

    def pair(self):
        # Only depths above two need a quorum. Always retain the short fallback.
        levels = self.levels
        self.levels = levels[:2]+[v for v in levels[2:] if v.bit_count()>=self.threshold]
        result = super().pair()
        self.levels = levels
        return result


if __name__=='__main__':
    modes = ('32_1','32_2','32_3','32_4','32_8','3_2','6_2','8_3')
    if len(sys.argv)>1:
        evaluate(int(sys.argv[1]),ROOT,modes,Quorum,rank=rank,dataset=both)
    else:
        report(ROOT,len(modes),643)
