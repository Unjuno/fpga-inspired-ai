"""Match descriptor capacity across two physically different queues."""
import sys
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage415'))
from banks415 import src,source,route

if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('policy,seed,cells,ram,mhz,slots\n')
        for d in (1,2,4):
            for policy,design in [('banks',src(d)),('shift',source(6*d))]:
                with tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)
                    (path/'design.v').write_text(design)
                    route(path,path,policy,'window',[6*d])
                    f.write((path/f'rows_{policy}.csv').read_text())
                    f.flush()
