import unittest
from keys import T,encode,ordered


class KeyTests(unittest.TestCase):
    def test_rounding_and_range(self):
        limit = 96*127**2
        for bits in (12,20,24):
            half = 1<<(33-bits)
            dot = T.tensor([[-limit,-half,-half+1,0,half-1,half,limit]])
            scale = T.tensor([[4095,1,1,1,1,1,4095]])
            result = encode(dot,scale,bits)[0].tolist()
            self.assertEqual(result[1:-1],[0,0,0,0,1])
            self.assertGreaterEqual(result[0],-(1<<(bits-1)))
            self.assertLess(result[-1],1<<(bits-1))

    def test_ties(self):
        scores = T.tensor([[1.,0.,3.,1.,4.,1.,7.]])
        self.assertEqual(ordered(scores).tolist(),[[0,2,3,4,6]])

    def test_packing(self):
        for bits in (12,20,24):
            scores = [-(1<<(bits-1)),-1,0,1,(1<<(bits-1))-1]
            pairs = [(s,i) for s in scores for i in (0,1,2047)]
            def packed(pair):
                s,i = pair
                return (s<<11)+(2047-i)
            self.assertEqual(sorted(pairs,key=packed,reverse=True),
                             sorted(pairs,key=lambda x:(-x[0],x[1])))
            for pair in pairs:
                self.assertEqual(2047-(packed(pair)&2047),pair[1])


if __name__=='__main__':
    unittest.main()
