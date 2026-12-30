"""Isolate direct recycling on simultaneous dequeue and enqueue."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage422'))
import pool422


def design(slots):
    src=pool422.design(slots,0)
    original='EXTRA || (|available) ? free_index : released'
    assert original in src
    return src.replace(original,'issue ? released : free_index').replace(
        'available[released]<=1;','if(!add) available[released]<=1;').replace(
        'available[allocated]<=0;','if(!issue) available[allocated]<=0;')


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('slots,seed,cells,ram,mhz,cycles,full_exchange,simultaneous\n')
        for slots in (12,24):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                fields=pool422.vectors(path,slots)
                pool422.simulate(path,design(slots),pool422.TB.replace('CYCLES',str(fields[0])))
                pool422.route(path,path,str(slots),'window',fields)
                f.write((path/f'rows_{slots}.csv').read_text())
                f.flush()
