"""Compare self-fed updates with frozen arbitration and two-successor policies."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage235'))
from dual import Dual
from tournament import Tournament
from adaptive import evaluate


class Frozen(Tournament):
    def observe(self,token,base,generated):
        if generated:
            self.push(token)
        else:
            super().observe(token,base,generated)


def factory(prompt,mode):
    if mode in ('recent','alternate','unique','frequent'):
        return Dual(prompt,mode)
    if mode=='freeze':
        return Frozen(prompt,'global')
    return Tournament(prompt,mode)


if __name__=='__main__':
    modes = ('recent','alternate','unique','frequent','abstain','global','set','freeze')
    evaluate(int(sys.argv[1]),ROOT,modes,factory)
