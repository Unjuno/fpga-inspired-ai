"""Route and replay a two-hit cap on the Stage 221 tables."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage221'))
from tiered import trace,main


def limited(t):
    alt = trace(t)
    for row in alt.view(-1,95):
        count = 0
        for i,value in enumerate(row.tolist()):
            if count==2:
                row[i] = -1
                count = 0
            else:
                count = count+1 if value>=0 else 0
    return alt


def rtl():
    src = (ROOT.parent/'stage221/cache.v').read_text()
    return src.replace('module cache(', 'module fifo_tables(')+(ROOT/'cap.v').read_text()


if __name__=='__main__':
    main(ROOT,limited,128,4,rtl())
