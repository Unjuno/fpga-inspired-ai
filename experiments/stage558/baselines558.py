"""Conventional context mixers under the lookup network training protocol."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage556'))
from lut556 import T, nn, F, W, V, write, run, gate


class Mixer(nn.Module):
    def __init__(self,split,kind,mode):
        super().__init__()
        self.embed = nn.Embedding(V,W)
        self.out = nn.Linear(W,V)
        self.kind,self.mode = kind,mode
        if kind=='dense':
            self.proj = nn.Linear(4*W,W)
        else:
            self.weight = nn.Parameter(T.randn(4,W)*.25)
            self.bias = nn.Parameter(T.zeros(W))

    def forward(self,x):
        e = self.embed(x)
        if self.mode=='hard':
            e = 2*gate(e,'hard')-1
        if self.kind=='dense':
            return self.out(F.relu(self.proj(e.flatten(1))))
        h = (e*self.weight).sum(1)+self.bias
        return self.out(h if self.kind=='linear' else T.tanh(h))


def baseline(job):
    return run(job,Mixer)


if __name__=='__main__':
    write(ROOT,((s,'0123',g,m) for s in range(201,207)
                for g in ('linear','tanh','dense') for m in ('hard','real')),baseline)
