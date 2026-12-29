import unittest
from combined import T,norm_fn,inverse,rom,weights,lookup


class Arithmetic(unittest.TestCase):
    def test_integer_weights(self):
        gap = T.arange(4096)
        for b in (6,10):
            table = (lookup(6)*(1<<b)).round().int()
            for mode in ('nearest','floor'):
                codes = ((gap.double()/256)*(23/16)*64).round().int()
                values = weights(codes,table,b,mode)
                expected = []
                for x in range(4096):
                    c = round(x*23/64)
                    exponent,addr = divmod(c,64)
                    value = round(2**(b-addr/64))
                    if mode=='nearest' and exponent:
                        value += 1<<(exponent-1)
                    expected.append(value>>exponent)
                self.assertEqual(values.tolist(),expected)
                p = norm_fn(b,mode,1)(T.tensor([[0.,100.,T.inf]]),0)
                self.assertTrue(p[0,0]>0 and (p[0,1:]==0).all())

    def test_reciprocal_range(self):
        d = T.arange(64,131073,dtype=T.int32)
        for n,tolerance in enumerate((.031,.001,.000024)):
            r = inverse(d,rom(4),4,n)
            self.assertLess(float((d*r.double()-1).abs().max()),tolerance)
