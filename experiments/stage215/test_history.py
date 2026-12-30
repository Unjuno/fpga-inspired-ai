"""Check availability, conflict eviction and boundaries."""
import unittest
from history import T,lookup,trace


class HistoryTests(unittest.TestCase):
    def test_no_lookahead(self):
        seq = [9,2,5,9,2,5,9,2,3,9,2,4]
        for k in (1,2,3):
            full = list(lookup(seq,k,256))
            for i in range(len(seq)):
                prefix = list(lookup(seq[:i]+[2047],k,256))
                self.assertEqual(prefix[-1],full[i])

    def test_collision(self):
        # The older IDs differ by 256, so both pairs have the same slot.
        seq = [1,2,3,257,2,4,1,2,5]
        out = list(lookup(seq,2,256))
        self.assertEqual(out[5],(-1,False))
        self.assertEqual(out[8],(-1,False))

    def test_reset_and_confirmation(self):
        alt,confirmed = trace(T.ones(190,dtype=T.long),2,256)
        for start in (0,95):
            self.assertEqual(alt[start:start+5].tolist(),[-1,-1,-1,1,1])
            self.assertEqual(confirmed[start:start+5].tolist(),[False,False,False,False,True])


if __name__=='__main__':
    unittest.main()
