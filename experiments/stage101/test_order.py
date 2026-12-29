import unittest
from order import effective,T,exponential
from online import stream


class TraceTest(unittest.TestCase):
    def test_reconstruction(self):
        T.manual_seed(101)
        q,k,v = [T.randn(2,4,33,24) for _ in range(3)]
        scores = (q@k.transpose(-1,-2))*(24**-.5)
        scores.masked_fill_(T.ones(33,33,dtype=T.bool).triu(1),-T.inf)
        for bits in (6,10):
            exp = exponential(bits)
            starts = list(range(0,33,8))
            for reverse in (False,True):
                order = starts[::-1] if reverse else starts
                p = effective(scores,8,order,exp)
                ref = stream(q,k,v,8,reverse,exp,'mapped')
                T.testing.assert_close(p@v,ref,atol=2e-6,rtol=1e-5)
