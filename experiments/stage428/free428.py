"""Route the shared-link allocator on the same traces as Stage 422."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage422'))
from pool422 import vectors,simulate,TB,route


def design(slots,lazy):
    return (ROOT/'free.v').read_text().replace('S=12',f'S={slots}').replace('LAZY=0',f'LAZY={lazy}')


def measure(lazy,dest):
    with (dest/'raw.csv').open('w') as f:
        f.write('slots,seed,cells,ram,mhz,cycles,full_exchange,simultaneous\n')
        for slots in (12,24):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                fields=vectors(path,slots)
                simulate(path,design(slots,lazy),TB.replace('CYCLES',str(fields[0])))
                route(path,path,str(slots),'window',fields)
                f.write((path/f'rows_{slots}.csv').read_text())
                f.flush()


if __name__=='__main__':
    measure(0,ROOT)
