"""Remove placement clock differences from the noisy holdout comparison."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage537'))
from hold537 import write, STATIC, MODES, TAILS, SKEWS

if __name__=='__main__':
    write(ROOT,((m,0,100,t,k,s,4) for m in STATIC+MODES for t in TAILS
                for k in SKEWS for s in range(99,115)))
