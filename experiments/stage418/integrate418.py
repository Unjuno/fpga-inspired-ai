"""Repeat the Stage 412 integration test with distributed issue."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage415'))
sys.path.insert(0,str(ROOT.parent/'stage412'))
from banks415 import src,simulate,route,model
from combined412 import vectors,TB

if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('depth,seed,cells,ram,mhz,cycles,grants\n')
        for d in (2,4):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                design=src(d)+(ROOT.parent/'stage407'/'split.v').read_text()+(ROOT.parent/'stage412'/'combined.v').read_text()
                fields=vectors(path,d,model)
                simulate(path,design,TB.replace('CYCLES',str(fields[0])))
                route(path,path,str(d),'combined',fields)
                f.write((path/f'rows_{d}.csv').read_text())
                f.flush()
