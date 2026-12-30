from pathlib import Path
import csv
import sys
from collections import Counter,defaultdict

ROOT = Path(__file__).resolve().parent


def pool(stage):
    totals = defaultdict(Counter)
    with (ROOT.parent/f'stage{stage}/raw.csv').open() as f:
        for r in csv.DictReader(f):
            key = r['mode'],r['policy']
            totals[key].update({k:int(r[k]) for k in ('bounds','checks','tries','skips','rescued','cost')})
            totals[key]['windows'] += 1
    return totals


if __name__=='__main__':
    for stage in sys.argv[1:] or ('283',):
        for key,r in pool(stage).items():
            t = 32*r['windows']
            print(*key,r['skips'],r['rescued'],round(r['bounds']/t,2),
                  round(100*r['skips']/t,2),round(100*(1-r['cost']/t/2944),2))
