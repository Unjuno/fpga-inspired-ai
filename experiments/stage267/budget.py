"""Count scoring program words including unsuccessful certification attempts."""
from pathlib import Path
import csv
from collections import Counter,defaultdict
ROOT = Path(__file__).resolve().parent


def main():
    totals = defaultdict(Counter)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage seed dataset k bound shift tokens attempts skips full_words candidate_words bound_words baseline_words projected_words'.split())
        for n in (264,265):
            with (ROOT.parent/f'stage{n}/raw.csv').open() as src:
                for r in csv.DictReader(src):
                    t,k,s = (int(r[key]) for key in ('tokens','k','skips'))
                    assert t%95==0
                    attempts = t-t//95
                    full = 2944*(t-s)
                    candidate = attempts*8*k
                    bound = attempts*7*128 if r['bound']=='prefix' else 0
                    base = t*2944
                    cost = full+candidate+bound
                    out.writerow([n,r['seed'],r['dataset'],k,r['bound'],r['shift'],t,
                                  attempts,s,full,candidate,bound,base,cost])
                    totals[n,k,r['bound'],r['shift']].update(base=base,cost=cost)
    for key,r in totals.items():
        print(*key,round(100*(1-r['cost']/r['base']),2))


if __name__=='__main__':
    main()
