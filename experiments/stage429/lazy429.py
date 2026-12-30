"""Avoid initializing pointer memory during reset."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage428'))
from free428 import measure

if __name__=='__main__':
    measure(1,ROOT)
