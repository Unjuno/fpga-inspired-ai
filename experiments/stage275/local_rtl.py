"""Verify the local depth sweep at fixed shortlist capacity."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage272'))
from verify import main

if __name__=='__main__':
    if len(sys.argv)>1:
        w = int(sys.argv[1])
        src = (ROOT/'multi.v').read_text().replace('parameter W=2',f'parameter W={w}')
        main(str(w),ROOT,source=src,drain=3,ways=w)
    else:
        parts = [(ROOT/f'rows_{w}.csv').read_text() for w in (2,4,8)]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('ways,route,cells,ram,MHz,frames,scores,winners\n'+''.join(parts))
