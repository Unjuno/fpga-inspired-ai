"""Count slower batches on a one MHz clock increase with paired word demands."""
from pathlib import Path
import csv
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
for n in (532,534):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        data = {(r['policy'],r['tail_ns'],r['skew'],r['seed'],int(r['mhz'])):float(r['us'])
                for r in csv.DictReader(f)}
    for h in range(98,102):
        delta = [data[m,t,k,s,h+1]-v for (m,t,k,s,freq),v in data.items() if freq==h]
        assert len(delta)==576
        print(n,h,h+1,sum(d>0 for d in delta),round(median(delta)*1000,2))
