import csv
from pathlib import Path
from collections import defaultdict
from statistics import median


def read(stage):
    with (Path(__file__).resolve().parent.parent/f'stage{stage}/raw.csv').open() as f:
        return list(csv.DictReader(f))


def group(rows,*keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


for (name,),rows in group(read(454),'variant').items():
    print(name,sum(int(r['total']) for r in rows))
for (name,),rows in group(read(455),'variant').items():
    print(name,rows[0]['cells'],round(median(float(r['mhz']) for r in rows),2))
for key,rows in group(read(456),'start','mode').items():
    finals = [seq[-1] for seq in group(rows,'seed').values()]
    print(*key,[int(r['step']) for r in finals],
          sum(int(r['block0'])+int(r['block2']) for r in finals))
for key,rows in group(read(457),'start','mode','phase','gating').items():
    print(*key,*(sum(int(r[k]) for r in rows) for k in ('input_bits','link_bits','mac_bits','total')))
