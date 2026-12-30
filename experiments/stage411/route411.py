"""Place and route each verified depth with three seeds."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage410'))
from window410 import DEPTHS,route,source
if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('depth,seed,cells,ram,mhz\n')
        for d in DEPTHS:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                (path/'design.v').write_text(source(d))
                route(path,path,str(d),'window',[])
                f.write((path/f'rows_{d}.csv').read_text())
                f.flush()
