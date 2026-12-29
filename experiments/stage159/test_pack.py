"""Check packed fields independently of retraining."""
import unittest
from pack import T,ROOT,encode,decode,pack,unpack


class PackTests(unittest.TestCase):
    def test_bits(self):
        for bits in (4,6,8):
            codes = T.arange(1<<bits)
            self.assertTrue(T.equal(codes,decode(encode(codes,bits),bits)))
        self.assertEqual(encode(T.tensor([3,12]),4),bytes([195]))

    def test_layout(self):
        rng = T.Generator().manual_seed(159)
        for k in (16,64,256):
            centers = T.randn(24,k,4,generator=rng)
            ids = T.randint(k,(24,2048),generator=rng)
            for bits in (4,6,8):
                for block in (True,False):
                    buf = pack(centers,ids,bits,block)
                    got,index = unpack(buf,k,bits,block)
                    self.assertTrue(T.equal(ids,index))
                    peak = centers.abs().amax((1,2) if block else (0,1,2),keepdim=True)
                    self.assertTrue(((got-centers).abs()<=peak/(2**bits-2)+1e-6).all())

    def test_artifact(self):
        buf = (ROOT/'head116.bin').read_bytes()
        c,ids = unpack(buf,16,6,True)
        self.assertTrue(T.isfinite(c).all())
        self.assertEqual(pack(c,ids,6,True),buf)


if __name__=='__main__':
    unittest.main()
