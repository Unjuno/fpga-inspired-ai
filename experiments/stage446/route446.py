from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
from projection import simulate,route

MODES=('dense','input','weight','both')


def design(mode):
    return (ROOT.parent/'stage445'/'dot.v').read_text().replace('EN=0',f'EN={MODES.index(mode)}')


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('mode,seed,cells,ram,mhz\n')
        for mode in MODES:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                (path/'design.v').write_text(design(mode))
                route(path,path,mode,'dot',[])
                f.write((path/f'rows_{mode}.csv').read_text())
                f.flush()
