"""Store context one-hot bits with every queued descriptor."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage410'))
from window410 import source,simulate,route,vectors,TB


def predecode(d):
    src=source(d)
    src=src.replace('reg [9:0] q[0:D-1];','reg [15:0] q[0:D-1];')
    src=src.replace('!busy[q[k][2:0]]','!(|(busy & q[k][15:10]))')
    src=src.replace('q[k] & {10{choose[k]}}','q[k][9:0] & {10{choose[k]}}')
    return src.replace('q[k]<=item;', "q[k]<={(6'b1 << item[2:0]),item};")


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('depth,seed,cells,ram,mhz,cycles\n')
        for d in (8,16,32):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                _,cycles=vectors(d,path)
                simulate(path,predecode(d),TB.replace('CYCLES',str(cycles)))
                route(path,path,str(d),'window',[cycles])
                f.write((path/f'rows_{d}.csv').read_text())
                f.flush()
