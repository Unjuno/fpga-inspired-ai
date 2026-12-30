"""Reserve one physical descriptor for the next simultaneous exchange."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage422'))
from pool422 import measure

if __name__=='__main__':
    measure(1,ROOT)
