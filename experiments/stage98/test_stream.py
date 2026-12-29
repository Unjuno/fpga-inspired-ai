import unittest
from online import T,stream,exponential


class StreamTest(unittest.TestCase):
    def test_exact(self):
        T.manual_seed(98)
        q,k,v = [T.randn(2,4,37,24,dtype=T.float64) for _ in range(3)]
        ref = T.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
        for size in (1,8,16,128):
            for rev in (False,True):
                got = stream(q,k,v,size,rev,lambda d:(-d).exp(),'exact')
                T.testing.assert_close(got,ref,atol=1e-12,rtol=1e-12)

    def test_mask(self):
        T.manual_seed(99)
        q,k,v = [T.randn(2,4,37,24) for _ in range(3)]
        for rev in (False,True):
            a = stream(q,k,v,8,rev,exponential(6),'mapped')
            changed = v.clone()
            changed[:,:,17:] += 100
            b = stream(q,k,changed,8,rev,exponential(6),'mapped')
            T.testing.assert_close(a[:,:,:17],b[:,:,:17],atol=0,rtol=0)
            T.testing.assert_close(a[:,:,0],v[:,:,0])
