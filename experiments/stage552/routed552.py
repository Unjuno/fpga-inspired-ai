"""Replay paired shifts with fresh seeds on existing placement clocks."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage551'))
from phase551 import write, routes, PAIRS
from time531 import routes as static_routes

if __name__=='__main__':
    clocks = list(routes())
    controls = {'both':'fixed','wait_bypass':'bypass'}
    clocks.extend((controls[m],p,h) for m,p,h in static_routes() if m in controls)
    assert len(clocks)==42
    write(ROOT,((m,p,h,k,s) for m,p,h in clocks for k in PAIRS for s in range(171,187)))
