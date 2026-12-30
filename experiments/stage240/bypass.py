"""Rate-limit generated writes while always advancing the query history."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage239'))
from ranked import Dual, evaluate, rank


class Bypass(Dual):
    def __init__(self,prompt,mode):
        super().__init__(prompt,'minimum')
        self.policy = mode
        self.step = 0

    def observe(self,token,base,generated):
        assert generated
        self.step += 1
        write = {'normal':True,'readonly':False,'agree':token==base,
                 'miss':self.pair()[0]<0,'half':self.step%2==0,
                 'quarter':self.step%4==0}[self.policy]
        if write:
            self.push(token)
        else:
            self.hist.append(token)


if __name__=='__main__':
    modes = ('normal','readonly','agree','miss','half','quarter')
    evaluate(int(sys.argv[1]),ROOT,modes,Bypass,rank=rank)
