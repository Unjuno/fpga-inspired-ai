"""Route each mixed precision policy through the same pairwise LUT encoder."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for n in (299,301):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from allocation301 import POLICIES,plan
from compose import collect,verify,build

if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in POLICIES
        limits = plan(mode)[1].tolist()
        verify(ROOT,mode,limits,build('pairs',limits))
    else:
        collect(ROOT,POLICIES)
