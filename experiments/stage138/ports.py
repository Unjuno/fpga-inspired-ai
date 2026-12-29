"""Hold row count fixed when varying the output bus."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage137'))
from fanout import run


if __name__=='__main__':
    run(ROOT,[(8,2,4),(8,4,4),(16,4,4)])
