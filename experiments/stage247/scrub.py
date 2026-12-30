"""Use a zero successor count as the empty marker after a serial RAM clear."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage246'))
from verify import main

if __name__=='__main__':
    if len(sys.argv)>1:
        main(sys.argv[1],ROOT,True)
    else:
        parts = [(ROOT/f'rows_{m}.csv').read_text() for m in ('add','5','6','7','8')]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('mode,route,cells,ram,MHz,queries,hits\n'+''.join(parts))
