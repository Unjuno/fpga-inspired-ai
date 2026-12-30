import unittest
import numpy as np
from combined458 import PERMS, fixed, fields, pack, changes, transitions


class CostTest(unittest.TestCase):
    def test_held_boundaries(self):
        rng = np.random.default_rng(458)
        x = rng.integers(-10,11,(3,24,4))
        q = rng.integers(-5,6,(24,16,4))
        x[:,:,0] = 0
        x[:,:,1] = 3
        q[:,:,1] = 2
        q[:,:,3] = 0
        for gated in (True,False):
            node,edges,wrap = fixed((x,q),gated)
            for _ in range(20):
                p = rng.integers(24,size=24)
                order = PERMS[p]
                predicted = (node[np.arange(24),p].sum() + wrap[p[-1],p[0]]
                             + edges[np.arange(23),p[:-1],p[1:]].sum())
                replay = changes(pack(fields((x,q),order))) + transitions(x,q,order,gated).sum()
                self.assertEqual(predicted,replay)

    def test_empty_group_rejected(self):
        with self.assertRaises(AssertionError):
            fixed((np.zeros((1,24,4),int),np.ones((24,16,4),int)),True)
