import unittest
import numpy as np
from dyadic import plans,lut,TRUE,CODES


def enumerate_trees(a,b,n):
    if n==1:
        yield (a,b)
    elif b>a+1:
        mid = (a+b)//2
        for i in range(1,n):
            for left in enumerate_trees(a,mid,i):
                for right in enumerate_trees(mid,b,n-i):
                    yield left+right[1:]


class TreeTest(unittest.TestCase):
    def test_objective(self):
        weights = np.random.default_rng(88).integers(0,10,2049)
        options = plans(weights,6)
        for n in range(1,7):
            def objective(knots):
                correction = CODES[2048:]*32-lut(knots)[2048:]
                return weights[:-1]@((correction-TRUE[:-1])**2)
            best = min(map(objective,enumerate_trees(0,2048,n)))
            self.assertAlmostEqual(best,options[n][0],delta=1e-5)
            self.assertAlmostEqual(best,objective(options[n][1]),delta=1e-5)
