import csv
from pathlib import Path
from collections import defaultdict

for stage in (374,375,376):
    with (Path(__file__).resolve().parent.parent/f'stage{stage}'/'raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    groups=defaultdict(list)
    for r in rows:
        key=(int(r['page']),r['policy']) if stage==374 else (int(r['banks']),r['layout'])
        if stage!=374 or r['budget']=='128':
            groups[key].append(r)
    fields='ticks alloc slack' if stage==374 else 'ideal serial cycles'
    print(stage,fields)
    for key,group in sorted(groups.items()):
        print(*key,*(sum(int(r[k]) for r in group) for k in fields.split()))
    if stage==376:
        print('elastic slower',sum(int(r['cycles'])>int(r['serial']) for r in rows))
