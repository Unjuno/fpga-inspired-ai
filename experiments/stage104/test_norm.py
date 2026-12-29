import unittest
from integer_norm import T,gain,gain_rom,normalized
from rsqrt import approximate,table


class Arithmetic(unittest.TestCase):
    def test_range_reduction(self):
        x = T.logspace(-5,6,5000)
        for layout in ('split','uniform'):
            approx = approximate(x,table(5,layout),layout,1)
            self.assertLess(float((approx*x.sqrt()-1).abs().max()),.00081)

    def test_gain(self):
        x = T.cat((T.arange(1,65537),T.logspace(4,9,10000).long()))
        got = gain(x,gain_rom(),1)
        self.assertLess(float((got.double()*(x.double()/96).sqrt()-1).abs().max()),.0005)

    def test_zero_and_constant(self):
        for bits in (6,8,10,12):
            for mode in ('0','1','exact','fp'):
                x = T.zeros(3,96)
                x[1] = 1
                x[2] = -1
                y = normalized(x,bits,mode,gain_rom())
                self.assertTrue(T.equal(y[0],x[0]))
                self.assertTrue(T.equal(y[1],-y[2]))
                self.assertLess(float((y-x).abs().max()),.02)
