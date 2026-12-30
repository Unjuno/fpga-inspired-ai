"""Floor old projection values before computing conservative temporal deltas."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage264'))
from certify import run,collect

if __name__=='__main__':
    settings = [(k,'independent',shift) for k in (4,16) for shift in (0,2,4,6,8)]
    if len(sys.argv)>1:
        run(int(sys.argv[1]),ROOT,settings)
    else:
        collect(ROOT,settings)
