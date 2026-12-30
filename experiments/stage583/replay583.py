"""Time a second-best check and exact replay on ambiguous scores."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage581'))
from top581 import main, setup

if __name__=='__main__':
    main(*setup(),root=ROOT,replay=True)
