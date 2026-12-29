import unittest
import numpy as np
from saturate import accumulate


class TestNarrowing(unittest.TestCase):
    def test_cancellation(self):
        x = np.array([30000,25000,-30000],dtype=np.int32).reshape(1,3,1)
        self.assertEqual(accumulate(x,16,'step').item(),2767)
        self.assertEqual(accumulate(x,16,'sat').item(),25000)
        self.assertEqual(accumulate(x,16,'wrap').item(),25000)

    def test_reference(self):
        terms = np.random.default_rng(70).integers(-62992,62993,(64,12,5),dtype=np.int32)
        for bits in (15,16,17,20):
            limit = 1<<(bits-1)
            def sat(v):
                return max(-limit,min(limit-1,v))
            for mode in ('sat','step','wrap'):
                got = accumulate(terms,bits,mode)
                for i,row in enumerate(terms):
                    for j,terms_j in enumerate(row.T):
                        v = 0
                        for t in terms_j:
                            v += int(t)
                            if mode=='step':
                                v = sat(v)
                        if mode=='wrap':
                            v = (v+limit)%(2*limit)-limit
                        self.assertEqual(got[i,j],sat(v))
