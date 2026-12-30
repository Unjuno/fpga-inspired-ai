"""Compare prompt-only direct mapping, XOR folding and full context retention."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage244'))
from split_gate import Dual, both, evaluate, rank, report


class Mapped(Dual):
    def __init__(self,prompt,mode):
        self.layout = mode
        super().__init__(prompt,'minimum')

    def slots(self):
        if self.layout=='fifo':
            yield from super().slots()
            return
        for k,table in self.tables.items():
            if len(self.hist)<k:
                continue
            key = tuple(self.hist[-k:])
            if self.layout=='full':
                address = key
            elif self.layout=='add':
                address = (key[0]+8*key[1])&63
            else:
                bits = int(self.layout)
                address = 0
                for i,token in enumerate(key):
                    shift = (3*i)%bits
                    address ^= (token << shift) ^ (token >> (bits-shift))
                address &= (1<<bits)-1
            yield key,table.setdefault(address,{})

    def push(self,token):
        if self.layout!='fifo':
            for key,entries in self.slots():
                if key not in entries:
                    entries.clear()
        super().push(token)

    def observe(self,token,base,generated):
        self.hist.append(token)


if __name__=='__main__':
    modes = ('fifo','full','add','5','6','7','8')
    if len(sys.argv)>1:
        evaluate(int(sys.argv[1]),ROOT,modes,Mapped,rank=rank,dataset=both)
    else:
        report(ROOT,len(modes),643)
