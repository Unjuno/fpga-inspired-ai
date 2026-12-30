import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent


def read(stage):
    with (ROOT/f'stage{stage}/raw.csv').open() as f:
        return list(csv.DictReader(f))


rows = read(477)+read(478)
for mode in dict.fromkeys(r['mode'] for r in rows):
    group = [r for r in rows if r['mode']==mode]
    p = int(mode[-1])
    print(mode,len(group),*(round(median(float(r[k]) for r in group),2)
                            for k in ('cells','mhz','wires')),
          round(median(float(r['mhz'])*p/4 for r in group),2),
          sum(int(r['flips']) for r in read(479) if r['mode']==mode))
