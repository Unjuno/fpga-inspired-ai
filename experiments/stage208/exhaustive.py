"""Combined reference without thresholding or early termination."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage207'))
from joint import main


if __name__=='__main__':
    main(sys.argv[1],ROOT,'full')
