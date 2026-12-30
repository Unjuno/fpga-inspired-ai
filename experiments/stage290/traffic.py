"""Charge packed lookup and insertion traffic separately on each snapshot."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
from statistics import median
ROOT = Path(__file__).resolve().parent


def main():
    routes = defaultdict(list)
    with (ROOT.parent/'stage289/raw.csv').open() as f:
        for r in csv.DictReader(f):
            routes[int(r['width'])].append(r)
    totals = defaultdict(Counter)
    for stage in (287,288):
        with (ROOT.parent/f'stage{stage}/raw.csv').open() as f:
            for r in csv.DictReader(f):
                group = 'earlier' if int(r['input'].split('_')[0])<124 else 'newer'
                t = totals[group,r['mode'],r['policy']]
                t['windows'] += 1
                t['skips'] += int(r['skips'])
                t['scoring'] += int(r['cost'])
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('dataset mode policy width windows skips scoring queries inserts cycles total baseline'.split())
        for (group,mode,policy),t in totals.items():
            width = int(''.join(c for c in policy if c.isdigit()))
            clocks = {int(r['cycles']) for r in routes[width]}
            assert clocks=={width//8+1}
            n = t['windows']
            queries,inserts = 31*n,32*n-t['skips']
            overhead = (queries+inserts)*clocks.pop()
            out.writerow([group,mode,policy,width,n,t['skips'],t['scoring'],queries,inserts,
                          overhead,t['scoring']+overhead,n*32*2944])
    for width,rows in routes.items():
        print(width,rows[0]['cells'],rows[0]['ram'],round(median(float(r['MHz']) for r in rows),2))


if __name__=='__main__':
    main()
