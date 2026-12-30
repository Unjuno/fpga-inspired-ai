"""Time compact lookup with full-width expansion and in-place mixing."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
for n in (570,572):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from compact572 import Compact
from inplace570 import main, inplace

if __name__=='__main__':
    main(ROOT,Compact,inplace)
