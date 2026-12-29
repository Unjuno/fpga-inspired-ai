"""Repeated narrowing versus narrowing once after summation."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage69'))
from overflow import narrow,shift,Down,T,trial
from block import evaluate
import copy


def accumulate(terms,bits,mode):
    if mode=='step':
        acc = terms[:,0].copy()
        acc = narrow(acc,bits,'sat')
        for i in range(1,terms.shape[1]):
            acc = narrow(acc+terms[:,i],bits,'sat')
        return acc
    return narrow(terms.sum(axis=1,dtype=np.int32),bits,mode)


class Limited(Down):
    def __init__(self,p,bits,mode):
        super().__init__(p,16,0,mode)
        self.bits = bits

    def forward(self,z):
        a = z.detach().numpy().reshape(-1,12,16)
        s = abs(a).max(2,keepdims=True)/31
        e = np.ceil(np.log2(np.where(s==0,1.,s))).astype(np.int32)
        q = np.rint(np.ldexp(a,-e)).clip(-31,31).astype(np.int32)
        w = self.q.reshape(96,12,16).transpose(1,2,0)
        partial = (q.transpose(1,0,2)@w).transpose(1,0,2)
        top = e.max(axis=1,keepdims=True)
        terms = shift(partial,top-e,'even')
        total = accumulate(terms,self.bits,self.mode)
        y = np.ldexp(total.astype('f'),top[:,0])*self.scale
        return T.from_numpy(y).reshape(*z.shape[:-1],96)


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    for bits in (15,16,17,20):
        for mode in ('sat','step','wrap'):
            m = copy.deepcopy(dense)
            for b in m.blocks:
                b.ff.down = Limited(b.ff.down,bits,mode)
            variants[bits,mode] = m
    evaluate(dense,variants,ROOT/'raw.csv','bits mode')


if __name__=='__main__':
    main()
