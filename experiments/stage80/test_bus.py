import unittest
import numpy as np
from bus import cost,encode,decode


class BusTest(unittest.TestCase):
    def test_codes(self):
        q = np.arange(-127,128,dtype='i1')
        for mode in ('twos','gray','sign'):
            np.testing.assert_array_equal(decode(encode(q,mode),mode),q)

    def test_physical_transitions(self):
        rng = np.random.default_rng(80)
        for n in (1,2,4,8):
            words = rng.integers(0,256,size=(8,64,6,n),dtype='u1')
            last = words[:,0]
            flag = np.zeros(last.shape[:-1],dtype=bool)
            plain = total = flips = 0
            for t in range(1,64):
                w = words[:,t]
                normal = np.bitwise_count(last^w).sum(-1)+flag
                inverse = np.bitwise_count(last^~w).sum(-1)+~flag
                newflag = inverse<normal
                sent = np.where(newflag[...,None],~w,w)
                flips += int((newflag!=flag).sum())
                total += int(np.bitwise_count(sent^last).sum())+int((newflag!=flag).sum())
                plain += int(np.bitwise_count(w^words[:,t-1]).sum())
                np.testing.assert_array_equal(np.where(newflag[...,None],~sent,sent),w)
                flag,last = newflag,sent
            self.assertEqual(cost(words),(plain,total,flips,8*63*6))
