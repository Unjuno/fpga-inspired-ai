from pathlib import Path
import csv
from statistics import median
ROOT=Path(__file__).resolve().parent.parent

for stage in (378,379,380):
    with (ROOT/f'stage{stage}'/'raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    print(stage,len(rows),'ID mismatches',sum(int(r['flips']) for r in rows))
    if stage==378:
        print('hidden mismatches',sum(int(r['diff_bits']) for r in rows))
        continue
    def key(r):
        return (r['profile'],r['block'],r['rep'],r['budget'] if stage==379 else '')
    def variant(r):
        return r.get('layout',(int(r['page']),int(r['budget'])))
    refs={key(r):int(r['ns']) for r in rows if variant(r) in ('dense',(0,0))}
    for profile in sorted(set(r['profile'] for r in rows)):
        for v in sorted(set(map(variant,rows))):
            group=[r for r in rows if r['profile']==profile and variant(r)==v]
            ratios=[int(r['ns'])/refs[key(r)] for r in group]
            print(profile,v,len(group),round(median(ratios),3),sum(x>1 for x in ratios))
