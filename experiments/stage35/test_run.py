import unittest

import run
import numpy as np


class SchedulingTest(unittest.TestCase):
    def test_all_masks(self):
        rng = np.random.default_rng(13)
        for d in run.SHAPES.values():
            weights = [rng.normal(0, .1, (a, b)).astype("f")
                       for a, b in zip(d, d[1:])]
            x = rng.standard_normal((8, d[0])).astype("f")
            y = np.arange(len(x))
            # Independent float64 reference with all intermediates retained.
            h = [x.astype(float)]
            for w in weights[:-1]:
                h.append(np.tanh(h[-1] @ w))
            p = np.exp(h[-1] @ weights[-1])
            g = (p / p.sum(1, keepdims=True) - np.eye(10)[y]) / run.BATCH
            expected = []
            for z, w in reversed(list(zip(h, weights))):
                expected.append(z.T @ g)
                g = (g @ w.T) * (1 - z*z)
            for mask in range(256):
                cuts = tuple(i+1 for i in range(8) if mask >> i & 1)
                segments, peak, _ = run.plan(d, cuts)
                arena = np.full(len(x)*peak, np.nan, dtype="f")
                grads = [np.zeros_like(w) for w in weights]
                run.backward(x, y, weights, grads, segments, arena)
                for actual, ref in zip(grads, reversed(expected)):
                    np.testing.assert_allclose(actual, ref, atol=1e-7, rtol=1e-4)

    def test_budget(self):
        for d in run.SHAPES.values():
            for cap in (96, 160, 224):
                choices = [run.select(d, cap*1024, p)
                           for p in ("full", "periodic", "search")]
                for m, _, peak, _ in choices:
                    self.assertLessEqual(m*peak*4, cap*1024)
                scores = [(-m, extra, peak) for m, _, peak, extra in choices]
                self.assertEqual(scores[-1], min(scores))
