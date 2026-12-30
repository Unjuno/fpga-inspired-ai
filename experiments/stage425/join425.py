"""Integrate the no-spare linked pool with Stage 407 control."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage422'))
sys.path.insert(0,str(ROOT.parent/'stage412'))
from pool422 import shared,design,simulate,route
from combined412 import vectors,TB


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('slots,seed,cells,ram,mhz,cycles,grants\n')
        for slots in (12,24):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                src=design(slots,0)+(ROOT.parent/'stage407'/'split.v').read_text()+(ROOT.parent/'stage412'/'combined.v').read_text()
                fields=vectors(path,slots//6,shared)
                simulate(path,src,TB.replace('CYCLES',str(fields[0])))
                route(path,path,str(slots),'combined',fields)
                f.write((path/f'rows_{slots}.csv').read_text())
                f.flush()
