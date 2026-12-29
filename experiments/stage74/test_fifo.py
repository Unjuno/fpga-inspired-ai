import itertools
import unittest
import numpy as np
from fifo import simulate
from replay import detect


def tick(stream,service,capacity):
    i = pending = left = peak = stalls = cycles = 0
    while i<len(stream) or pending:
        if i<len(stream):
            if stream[i] and pending==capacity:
                stalls += 1
            else:
                pending += stream[i]
                i += 1
        peak = max(peak,pending)
        if pending:
            if not left:
                left = service
            left -= 1
            if not left:
                pending -= 1
        cycles += 1
    return peak,stalls,cycles


class ReplayTest(unittest.TestCase):
    def test_queue(self):
        for stream in itertools.product((0,1),repeat=9):
            for service in (1,2,3,5):
                for cap in (1,2,4,10):
                    self.assertEqual(tick(stream,service,cap),
                                     simulate(np.flatnonzero(stream),len(stream),service,cap))

    def test_overflow(self):
        t = np.array(list(itertools.product(range(-9,10),repeat=3)),dtype=np.int32)[:,:,None]
        acc,flag = detect(t,4)
        prefix = t.cumsum(axis=1)
        np.testing.assert_array_equal(flag,((prefix< -8)|(prefix>7)).any(1))
        np.testing.assert_array_equal(acc,(prefix[:,-1]+8)%16-8)
