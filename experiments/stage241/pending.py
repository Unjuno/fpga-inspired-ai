"""Measure stale reads with a fixed-latency FIFO of transition writes."""
from collections import deque
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage239'))
from ranked import Dual, evaluate, rank


class Delayed(Dual):
    def __init__(self,prompt,mode):
        super().__init__(prompt,'minimum')
        self.delay = int(mode)
        self.pending = deque()

    def observe(self,token,base,generated):
        assert generated
        self.pending.append((self.hist[-3:],token))
        history = self.hist
        if len(self.pending)>self.delay:
            # Commit with the original address and tag, reading current counts.
            self.hist,old = self.pending.popleft()
            self.push(old)
            self.hist = history
        history.append(token)


if __name__=='__main__':
    evaluate(int(sys.argv[1]),ROOT,(0,1,2,4,8,16,32),Delayed,rank=rank)
