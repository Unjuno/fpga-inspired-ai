import math
import unittest
from exp2 import T,approx,index,model,trial


class TestExp(unittest.TestCase):
    def test_grid(self):
        x = T.arange(0,4097).float()/32
        for f in (0,2,4,6,8):
            idx = index(x,f,23/16)
            self.assertTrue((idx[1:]>=idx[:-1]).all())
            gaps = T.stack((T.zeros_like(x),x,T.full_like(x,T.inf)),1)
            got = approx(f,23/16)(gaps,0)
            y = T.tensor([2**(-round(float(v)*23/16*(1<<f))/(1<<f))
                          if v*23/16<128 else 0 for v in x],dtype=T.float64)
            T.testing.assert_close(got[:,1].double(),y/(1+y),atol=1e-8,rtol=2e-6)
            self.assertTrue((got[:,2]==0).all())
            T.testing.assert_close(got.sum(-1),T.ones_like(x))

    @T.no_grad()
    def test_causal(self):
        dense = trial.make('A',34101,'eager').eval()
        m = model(dense,approx(6,math.log2(math.e)))
        x = T.arange(64).view(1,-1)
        y = x.clone()
        y[:,32:] += 100
        T.testing.assert_close(m(x)[:,:32],m(y)[:,:32],rtol=0,atol=0)
