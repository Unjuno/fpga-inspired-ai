"""Limit cache authority to the start of a continuation, with matched late controls."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage229'))
from adaptive import Predictor,evaluate


class Horizon(Predictor):
    def __init__(self,prompt,mode):
        super().__init__(prompt,False,'freeze')
        self.mode = mode
        self.start = 'late' not in mode
        self.length = int(mode[-1])
        self.context = len(self.hist)

    def choose(self):
        alt,confident = super().choose()
        step = len(self.hist)-self.context
        active = step<self.length if self.start else step>=32-self.length
        return alt,active and (confident if 'global' in self.mode else alt>=0)


MODES = ['early1','late1','global_early1','global_late1',
         'early4','late4','global_early4','global_late4']
if __name__=='__main__':
    evaluate(int(sys.argv[1]),ROOT,MODES,Horizon)
