"""Align integer block dot products to the largest per-token exponent."""
import copy
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage61'))
from block import T, trial, evaluate
import numpy as np


def shift(x,d,mode):
    if mode=='floor':
        return x >> d
    if mode=='zero':
        return np.sign(x)*(np.abs(x)>>d)
    if mode=='even':
        q = x>>d
        # Offset by half minus one for even lower neighbor, half for odd.
        half = (1<<d)>>1
        return (x+half-((d>0)&((q&1)==0)))>>d
    raise ValueError(mode)


def align(products,exponents,guard,mode):
    common = exponents.max(axis=1,keepdims=True)-guard
    delta = common-exponents
    assert delta.max()<=30 and delta.min()>=-8
    shifted = shift(products<<np.maximum(-delta,0),np.maximum(delta,0),mode)
    return np.ldexp(shifted.sum(axis=1,dtype=np.int32).astype('f'),common[:,0])


class Down(T.nn.Module):
    def __init__(self,linear,group,guard,mode):
        super().__init__()
        w = linear.weight.detach().numpy()
        self.scale = np.maximum(abs(w).max(axis=1),1e-12)/127
        self.q = np.rint(w/self.scale[:,None]).astype(np.int32)
        self.group,self.guard,self.mode = group,guard,mode
        assert w.shape==(96,192) and linear.bias is None
        assert 192*31*127*(1<<guard)+192 < 2**31

    def forward(self,z):
        a = z.detach().numpy().reshape(-1,192//self.group,self.group)
        s = abs(a).max(axis=2,keepdims=True)/31
        e = np.ceil(np.log2(np.where(s==0,1.,s))).astype(np.int32)
        q = np.rint(np.ldexp(a,-e)).clip(-31,31).astype(np.int32)
        w = self.q.reshape(96,-1,self.group).transpose(1,2,0)
        products = (q.transpose(1,0,2)@w).transpose(1,0,2)
        if self.mode=='wide':
            y = np.ldexp(products.astype('d'),e).sum(axis=1).astype('f')
        else:
            y = align(products,e,self.guard,self.mode)
        return T.from_numpy(y*self.scale).reshape(*z.shape[:-1],96)


def model(dense,group,guard,mode):
    m = copy.deepcopy(dense)
    for b in m.blocks:
        b.ff.down = Down(b.ff.down,group,guard,mode)
    return m


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {(16,0,'wide'):model(dense,16,0,'wide')}
    for mode in ('floor','zero','even'):
        for guard in (0,1,2,4,8):
            variants[16,guard,mode] = model(dense,16,guard,mode)
    evaluate(dense,variants,ROOT/'raw.csv','group guard mode')


if __name__=='__main__':
    main()
