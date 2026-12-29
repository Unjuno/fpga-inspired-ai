import unittest
import math
from block import quant,T


class TestQuant(unittest.TestCase):
    def test_scalar_reference(self):
        values = [0.,0.,0.,0.,-7.,-2.5,1.5,3.5,7.01,-1.,3.,-5.,.125,-.03125,0.,.5]
        x = T.tensor(values,dtype=T.float64).view(2,2,4)
        for bits in (4,6,8):
            for mode in ('float','pow2'):
                expected = []
                for start in range(0,len(values),4):
                    chunk = values[start:start+4]
                    scale = max(map(abs,chunk))/((1<<(bits-1))-1) or 1.
                    if mode=='pow2':
                        scale = 2**math.ceil(math.log2(scale))
                    expected.extend(round(v/scale)*scale for v in chunk)
                y = quant(x,bits,4,mode)
                T.testing.assert_close(y,T.tensor(expected,dtype=x.dtype).view_as(x))

    def test_payload_bounds(self):
        x = T.randn(5,192,generator=T.Generator().manual_seed(61))
        for group in (4,8,16,32,64,192):
            for bits in (4,6,8):
                y = quant(x,bits,group,'pow2')
                scale = (x.view(-1,group).abs().amax(1)/((1<<(bits-1))-1)).log2().ceil().exp2()
                self.assertTrue(((y-x).abs().view(-1,group).amax(1)<=scale/2).all())
