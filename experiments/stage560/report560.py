"""Mean NLL in nats and top-1 accuracy across matched training seeds."""
from pathlib import Path
import csv
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent


def read(n):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        return list(csv.DictReader(f))


rows = read(556)+read(557)+read(558)
for split,kind,mode in dict.fromkeys((r['split'],r['gate'],r['mode']) for r in rows):
    print(split,kind,mode,end=' ')
    for d in ('329','364'):
        group = [r for r in rows if (r['split'],r['gate'],r['mode'],r['domain'])==(split,kind,mode,d)]
        assert len(group)==6
        print(*(round(mean(float(r[k]) for r in group),4) for k in ('nll','acc')),end=' ')
    print()
for mode in ('hard','soft'):
    for d in ('329','364'):
        group = [r for r in read(559) if r['mode']==mode and r['domain']==d]
        assert len(group)==6
        print('threshold',mode,d,*(round(mean(float(r[k]) for r in group),4)
              for k in ('hard_nll','hard_acc','constants')))
