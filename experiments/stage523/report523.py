"""Compare holdout medians, paired wins and internal timing estimates."""
from pathlib import Path
from statistics import median
import csv

ROOT = Path(__file__).resolve().parent.parent


def read(n):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        return list(csv.DictReader(f))


runs = read(522)
routes = read(518)+read(523)
for m in ('strict','bypass','3','6'):
    group = [r for r in routes if r['depth']=='16' and r['policy']==m]
    assert len(group)==3
    mhz = median(float(r['mhz']) for r in group)
    print(m,group[0]['cells'],round(mhz,2))
    for skew in ('even','0','1'):
        samples = {(r['policy'],r['seed']):int(r['cycles']) for r in runs if r['skew']==skew}
        delta = [samples[m,str(i)]-samples['strict',str(i)] for i in range(83,99)]
        cycles = median(samples[m,str(i)] for i in range(83,99))
        print(skew,cycles,round(cycles/mhz,2),sum(v<0 for v in delta),median(delta))
