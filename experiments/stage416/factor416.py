"""Separate effects of capacity partitioning and issue arbitration."""
from pathlib import Path
import csv
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage415'))
from banks415 import workloads,model,verify

if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('path order seed depth storage priority cycles stalls stranded unused_slot_cycles peak'.split())
        for d in (1,2,4,8):
            with tempfile.TemporaryDirectory() as tmp:
                pooled=verify(Path(tmp),d,True)
            for (key,jobs),ref in zip(workloads(),pooled):
                assert list(key)==ref[:3]
                for shared in (False,True):
                    for oldest in (False,True):
                        _,stats=model(jobs,d,shared,oldest)
                        if shared and oldest:
                            assert stats==ref[4:]
                        w.writerow([*key,d,'shared' if shared else 'banks','oldest' if oldest else 'rr',*stats])
            f.flush()
