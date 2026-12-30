"""Use fresh placement seeds and multiple precision masks."""
from pathlib import Path
from functools import partial
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage336'))
from tree336 import tree,design,collect,frontier,cuts,verify,router,timing

MODES = [f'{p}_{m}' for p in ('40','43','47') for m in ('base','cross','onehot')]


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        p,m = mode.split('_')
        levels = cuts(int(frontier()[p]['mask'])).tolist()
        src = design(m,levels) if m=='base' else tree(m,levels)
        verify(ROOT,mode,levels,src,router=partial(router,extra=timing,seeds=(4,5,6)))
    else:
        collect(ROOT,MODES,3)
