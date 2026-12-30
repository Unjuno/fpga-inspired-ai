"""Parallel suffix matching against a fixed prompt using one bit per position."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage244'))
from split_gate import both,evaluate,rank,report


class ShiftMatch:
    mode = 'minimum'

    def __init__(self,prompt,limit):
        self.ids = prompt[1:]
        self.masks = {}
        # Only endpoints with a known successor can make predictions.
        for i,token in enumerate(self.ids[:-1]):
            self.masks[token] = self.masks.get(token,0) | (1<<i)
        self.levels = [0]*limit
        for token in self.ids:
            self.advance(token)

    def advance(self,token):
        mask = self.masks.get(token,0)
        self.levels = [mask]+[(old<<1)&mask for old in self.levels[:-1]]

    def pair(self):
        for endpoints in reversed(self.levels[1:]):
            if not endpoints:
                continue
            return self.reduce_mask(endpoints)
        return -1,0,-1,0

    def reduce_mask(self,endpoints):
        a,b,n,m = -1,-1,0,0
        while endpoints:
            bit = endpoints & -endpoints
            token = self.ids[bit.bit_length()]
            endpoints ^= bit
            if token==a:
                n = min(3,n+1)
            elif token==b:
                a,n,b,m = b,min(3,m+1),a,n
            else:
                a,n,b,m = token,1,a,n
        return a,n,b,m


    def observe(self,token,base,generated):
        self.advance(token)


if __name__=='__main__':
    modes = (2,3,4,6,8,16,32)
    if len(sys.argv)>1:
        evaluate(int(sys.argv[1]),ROOT,modes,ShiftMatch,rank=rank,dataset=both)
    else:
        report(ROOT,len(modes),643)
