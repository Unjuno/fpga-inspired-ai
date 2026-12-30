"""Apply deferred refill to strict and unrestricted bypass."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage526'))
from check526 import main, model
from path525 import base


def run(d,profile,seed,m,delay_override=None):
    return model(d,profile,seed,m,delay_override,reuse=False)


POLICIES = ('strict','bypass')


def design(codes,d,m):
    src = base(codes,d,m)
    assert ' || (pop && selected==g)' in src
    return src.replace(' || (pop && selected==g)','')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,POLICIES,design,run)
