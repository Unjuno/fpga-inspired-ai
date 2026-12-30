"""Cross-check the two parallel two-way tiers against the Stage 220 trace."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for n in (216,220):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from ways import T,replay as lookup
from replay import main


def trace(t):
    return T.tensor([v for seq in t.view(-1,95).tolist()
                     for v in lookup(seq,((3,128),(2,128)),2,'fifo')])


if __name__=='__main__':
    main(ROOT,trace,128,4)
