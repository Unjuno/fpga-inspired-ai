import unittest
from adaptive import Predictor,update


class CounterTest(unittest.TestCase):
    def test_saturate(self):
        self.assertEqual([update(i,True) for i in range(4)],[1,2,3,3])
        self.assertEqual([update(i,False) for i in range(4)],[0,0,1,2])

    def test_feedback(self):
        for feedback,expected in [('freeze',2),('self',3),('shadow',1)]:
            p = Predictor([0,7,7,7,7],False,feedback)
            self.assertEqual(p.choose(),(7,True))
            p.observe(7,3,True)
            self.assertEqual(p.counts[()],expected)

    def test_longest_match_only(self):
        p = Predictor([0]+[7]*7,True,'freeze')
        self.assertEqual(p.counts[(7,7)],2)
        self.assertEqual(p.counts[(7,7,7)],3)
        p.observe(1,1,True)
        self.assertEqual(p.counts[(7,7,7)],3)

    def test_evict(self):
        p = Predictor([0,1,2,3,1,2,3],True,'freeze')
        self.assertIn((1,2),p.counts)
        for v in [65,2,3,129,2,3]:
            p.observe(v,v,True)
        self.assertNotIn((1,2),p.counts)


if __name__=='__main__':
    unittest.main()
