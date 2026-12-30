"""Pool raw window counts without weighting short documents more heavily."""
from collections import defaultdict,Counter
from pathlib import Path
import csv
ROOT = Path(__file__).resolve().parent


def report(root,count,windows=319):
    parts = [(root/f'rows_{s}.csv').read_text() for s in (116,117,118)]
    assert all(len(p.splitlines())==windows*count for p in parts)
    path = root/'raw.csv'
    fields = 'tokens correct prefix unique repeat4 longest_run matches uses changes'.split()
    path.write_text('seed,mode,input,window,'+','.join(fields)+'\n'+''.join(parts))
    totals = defaultdict(Counter)
    with path.open() as f:
        for row in csv.DictReader(f):
            totals[row['mode']].update({k:int(row[k]) for k in fields})
    for mode,r in totals.items():
        assert r['tokens']==windows*3*32
        print(mode,r['correct'],r['prefix'],r['uses'],r['changes'],
              *[round(r[k]/(windows*3),2) for k in ('unique','repeat4','longest_run')])


if __name__=='__main__':
    report(ROOT,9)
