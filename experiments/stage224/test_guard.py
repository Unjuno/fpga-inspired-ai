import unittest
import random
from guard import Cache
from rollout import candidate
from guard import allow,repeats


class GuardTests(unittest.TestCase):
    def test_incremental_matches_replay(self):
        rng = random.Random(224)
        for vocab in (1,4,64,2048):
            seq = [rng.randrange(vocab) for _ in range(96)]
            state = Cache(seq[:1])
            for i in range(1,96):
                self.assertEqual(state.query(),candidate(seq[:i],'tiers'))
                state.push(seq[i])

    def test_overlap(self):
        self.assertFalse(repeats([1,1],1,3))
        self.assertTrue(repeats([1,1,1],1,3))
        self.assertTrue(repeats([1,2,3,1,2],3,3))
        self.assertFalse(repeats([1,2,3,1,2],4,3))

    def test_cap(self):
        self.assertTrue(allow('cap2',[],1,5))
        self.assertFalse(allow('cap2',[],2,5))
        self.assertFalse(allow('cap2',[],0,-1))


if __name__=='__main__':
    unittest.main()
