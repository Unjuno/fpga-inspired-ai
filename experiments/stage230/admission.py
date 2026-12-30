"""Separate history advancement from admission of self-generated successors."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage229'))
from adaptive import Predictor,evaluate

MODES = ['live','frozen','base_only','frozen_cap','frozen_global','frozen_local']


class Admission(Predictor):
    def __init__(self,row,mode):
        self.mode = mode
        self.streak = 0
        super().__init__(row,mode=='frozen_local','freeze')

    def choose(self):
        alt,confident = super().choose()
        take = alt>=0
        if self.mode=='frozen_cap':
            take &= self.streak<2
        if self.mode in ('frozen_global','frozen_local'):
            take &= confident
        return alt,take

    def observe(self,token,base,generated):
        if not generated:
            return super().observe(token,base,False)
        _,take = self.choose()
        self.streak = self.streak+1 if take else 0
        if self.mode=='live' or (self.mode=='base_only' and not take):
            self.push(token)
        else:
            self.hist.append(token)


if __name__=='__main__':
    evaluate(int(sys.argv[1]),ROOT,MODES,Admission)
