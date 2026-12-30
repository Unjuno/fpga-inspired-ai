"""Replay pass incumbents under the same budgets as Stage 312."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage312'))
from budgets312 import main

if __name__=='__main__':
    main(ROOT,ROOT.parent/'stage325')
