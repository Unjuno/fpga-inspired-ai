import csv
from collections import Counter,defaultdict
from pathlib import Path


def report(root,fields):
    totals = defaultdict(Counter)
    with (root/'raw.csv').open() as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in fields)
            totals[key].update({k:int(r[k]) for k in ('tokens','baseline','taken','hits','lost','correct','calls') if k in r})
    for key,r in totals.items():
        assert r['correct']==r['baseline']+r['hits']-r['lost']
        print(*key,f"{r.get('calls',r['tokens'])/r['tokens']:.2%}",r['taken'],r['hits'],r['lost'],r['hits']-r['lost'])


if __name__=='__main__':
    report(Path(__file__).resolve().parent,['method','permille'])
