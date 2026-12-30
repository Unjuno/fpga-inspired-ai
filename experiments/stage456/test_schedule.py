import unittest
from itertools import product
import numpy as np
from alternate456 import solve, changes


class ScheduleTest(unittest.TestCase):
    def test_boundary_costs(self):
        rng = np.random.default_rng(456)
        for positions in (1,3):
            for groups in (1,2,4):
                for _ in range(12):
                    words = rng.integers(0,256,(positions,groups,3,4))
                    def cost(path):
                        stream = words[:,np.arange(groups),list(path),:].reshape(-1)
                        return changes(stream)
                    path,value = solve(words)
                    self.assertEqual(value,cost(path))
                    self.assertEqual(value,min(map(cost,product(range(3),repeat=groups))))
