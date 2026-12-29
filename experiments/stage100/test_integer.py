import unittest
from integer import T,rescale,accumulate,lookup


class TestInteger(unittest.TestCase):
    def test_shift(self):
        T.manual_seed(100)
        x = T.randint(-(1<<29),1<<29,(4096,),dtype=T.int32)
        x[:257] = T.arange(-128,129)
        for shift in range(36):
            d = T.full_like(x,shift)
            ref = x.double()/(1<<shift)
            self.assertTrue(T.equal(rescale(x,d,'even'),ref.round().int()))
            self.assertTrue(T.equal(rescale(x,d,'floor'),ref.floor().int()))

    def test_single_tile(self):
        T.manual_seed(101)
        q,k,v = [T.randn(1,4,16,24) for _ in range(3)]
        table = (lookup(6)*1024).round().int()
        scale = T.full((1,4,1,24),.03125)
        for reverse in (False,True):
            y = accumulate(q,k,v,scale,table,4,'even',reverse,[0,0])
            T.testing.assert_close(y[:,:,0],(v[:,:,0]/scale[:,:,0]).round().clamp(-127,127)*scale[:,:,0])
            self.assertTrue(y.isfinite().all())
