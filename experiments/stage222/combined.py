"""Launch the base head only on a miss in both tiers."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for n in (219,221):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from tiered import trace
from skip import main


if __name__=='__main__':
    main(ROOT,trace,4,ROOT.parent/'stage221/cache.v')
