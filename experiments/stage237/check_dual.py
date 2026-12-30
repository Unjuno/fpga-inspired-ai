"""Check every frequent-successor suggestion and route the standalone cache."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for n in (216,235):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from dual import trace,T
from replay import main


def frequent(t):
    a,n,b,m = trace(t)
    return T.where(m>n,b,a)


def rtl():
    return (ROOT/'dual.v').read_text()+(ROOT/'cache.v').read_text()


if __name__=='__main__':
    main(ROOT,frequent,128,4,rtl())
