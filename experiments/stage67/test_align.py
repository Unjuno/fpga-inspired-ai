import unittest
import numpy as np
from align import T, Down, align, shift


class Arithmetic(unittest.TestCase):
    def test_signed_rounding(self):
        x = np.arange(-65536,65537,dtype=np.int32)
        for d in range(31):
            ref = x.astype(float)/(1<<d)
            for mode,op in [('floor',np.floor),('zero',np.trunc),('even',np.rint)]:
                got = shift(x,np.full_like(x,d),mode)
                np.testing.assert_array_equal(got,op(ref))

    def test_block_reference(self):
        rng = np.random.default_rng(67)
        x = rng.integers(-63000,63001,(17,12,96),dtype=np.int32)
        e = rng.integers(-15,3,(17,12,1),dtype=np.int32)
        for guard in (0,1,2,4,8):
            common = e.max(axis=1,keepdims=True)-guard
            for mode,op in [('floor',np.floor),('zero',np.trunc),('even',np.rint)]:
                ref = op(np.ldexp(x.astype(float),e-common)).sum(axis=1)
                y = np.ldexp(ref.astype('f'),common[:,0])
                np.testing.assert_array_equal(align(x,e,guard,mode),y)

    def test_wide(self):
        T.manual_seed(67)
        layer = T.nn.Linear(192,96,bias=False)
        z = T.randn(2,12,192)
        z[0,0] = 0
        for g in (4,8,16,32,64,192):
            a = z.double().view(2,12,-1,g)
            s = a.abs().amax(-1,keepdim=True)/31
            s = T.where(s==0,1.,s).log2().ceil().exp2()
            a = ((a/s).round()*s).reshape_as(z)
            w = layer.weight.double()
            scale = w.abs().amax(1,keepdim=True)/127
            ref = (a@((w/scale).round()*scale).T).float()
            T.testing.assert_close(Down(layer,g,0,'wide')(z),ref,atol=1e-6,rtol=1e-5)
