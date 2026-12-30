"""Benchmark sparse count storage and full probability output."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
for n in (570,574):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from sparse574 import Sparse
from inplace570 import main, inplace

if __name__=='__main__':
    main(ROOT,Sparse,inplace)
