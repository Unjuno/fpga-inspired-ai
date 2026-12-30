"""Perturb each nonzero deadline by an independent integer in [-4,4] ns."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage532'))
from grid532 import write, MODES, CLOCKS, TAILS, SKEWS

if __name__=='__main__':
    write(ROOT,((m,0,h,t,k,s,4) for m in MODES for h in CLOCKS for t in TAILS
                for k in SKEWS for s in range(83,99)))
