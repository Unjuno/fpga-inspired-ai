"""Compare delayed qualification and greedy oldest-first filtering."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for n in (253,259):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from verify_scan import main
from disjoint import Disjoint

MODES = ('all_context','old_context','all_transition','old_transition')
if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        extra = int(mode.endswith('transition'))
        thin = int(mode.startswith('old'))
        design = (ROOT/'spaced.v').read_text().replace('EXTRA=0, THIN=0',f'EXTRA={extra}, THIN={thin}')
        main(6,ROOT,factory=lambda prompt: Disjoint(prompt,mode),design=design,label=mode)
    else:
        parts = [(ROOT/f'rows_{mode}.csv').read_text() for mode in MODES]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('mode,route,cells,ram,MHz,queries,hits,pairs\n'+''.join(parts))
