"""Compare deferred controllers at identical clocks across a sampling boundary."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage531'))
from time531 import write, routes, SKEWS, TAILS

MODES = ('wait_strict','wait_bypass','both')
CLOCKS = range(98,103)

if __name__=='__main__':
    assert min(h for m,p,h in routes() if m in MODES)>=max(CLOCKS)
    write(ROOT,((m,0,h,t,k,s) for m in MODES for h in CLOCKS for t in TAILS
                for k in SKEWS for s in range(83,99)))
