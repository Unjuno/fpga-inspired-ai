"""Check the three exported head formats and the reserved assignment rule."""
import unittest
import numpy as np
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage175'))
from dedup import T,unique,load,packed
from generalize import decode,restore


def read_reserved(seed):
    buf = (ROOT/f'head_{seed}.bin').read_bytes()
    assert len(buf)==27648
    centers = T.from_numpy(np.frombuffer(buf[:6144],dtype='<f4').copy()).view(24,16,4)
    ids = decode(buf[6144:],4).view(21,2048)
    x = T.arange(2048)
    return centers,T.cat((ids,T.stack([x&15,(x>>4)&15,x>>8])))


class ExportTests(unittest.TestCase):
    def test_reserved(self):
        for seed in (116,117,118):
            c,ids = read_reserved(seed)
            self.assertEqual(len(ids.T.unique(dim=0)),2048)
            self.assertEqual(len(restore(c,ids).unique(dim=0)),2048)

    def test_rounded(self):
        for seed in (116,117,118):
            c,ids = load(seed,4)
            buf,_,_ = packed(c,ids)
            self.assertEqual(buf,(ROOT.parent/f'stage174/head_{seed}.bin').read_bytes())

    def test_representatives(self):
        for seed in (116,117,118):
            for warm in (0,4):
                c,ids = load(seed,warm)
                codes,inverse,reps,count = unique(ids)
                self.assertTrue(T.equal(codes[:,inverse],ids))
                self.assertTrue(T.equal(codes,ids[:,reps]))
                self.assertTrue((reps[inverse]<=T.arange(2048)).all())
                self.assertEqual(int(count.sum()),2048)


if __name__=='__main__':
    unittest.main()
