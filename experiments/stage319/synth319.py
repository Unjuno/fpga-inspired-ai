"""Route each mixed precision policy through the same pairwise LUT encoder."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for n in (299,318):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from finalists318 import LEVELS as POLICIES
from compose import collect,verify,build

if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in POLICIES
        limits = POLICIES[mode].tolist()
        verify(ROOT,mode,limits,build('pairs',limits))
    else:
        collect(ROOT,POLICIES)
