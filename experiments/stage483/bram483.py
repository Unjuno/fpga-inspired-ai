"""Compare 34-bit stored markers with implicit four-beat framing."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage482'))
from route482 import main
from fold477 import fold


def bram(codes,s,d,kind):
    assert kind in ('stored','implicit') and 2<=d<=256
    src = (ROOT/'prefetch.v').read_text().replace('DEPTH=6',f'DEPTH={d}')
    return fold(codes,s).replace('module head(','module core(')+src.replace('REFRAME=0',f'REFRAME={int(kind=="implicit")}')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,('stored','implicit'),bram)
