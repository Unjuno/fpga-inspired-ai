"""Independently gate updates to short and long successor memories."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage239'))
from ranked import Dual, evaluate, rank
from guard import corpus, T
from aggregate_guard import report


class Split(Dual):
    def __init__(self,prompt,mode):
        self.enabled = '23'
        super().__init__(prompt,'minimum')
        self.enabled = mode

    def slots(self):
        for key,entries in super().slots():
            if str(len(key)) in self.enabled:
                yield key,entries

    def pair(self):
        saved = self.enabled
        self.enabled = '23'
        pair = super().pair()
        self.enabled = saved
        return pair


def both():
    a,x = corpus()
    b,y = corpus(ROOT.parent/'stage242')
    return a+b,T.cat((x,y))


if __name__=='__main__':
    modes = ('none','2','3','23')
    if len(sys.argv)>1:
        evaluate(int(sys.argv[1]),ROOT,modes,Split,rank=rank,dataset=both)
    else:
        report(ROOT,len(modes),643)
