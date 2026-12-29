"""Find reusable sparse subset sums across fixed dot products."""
import csv
import json
import sys
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage139'))
from partition import cost,order


def price(key):
    return cost(tuple(v for _,v in key)+(0,)*(4-len(key)))


def plan(rows,mode):
    terms = [{(i,v) for i,v in enumerate(w) if v} for w in rows]
    groups = [[] for w in rows]
    if mode in ('share','quad'):
        candidates = defaultdict(list)
        for j,row in enumerate(terms):
            for size in ((4,) if mode=='quad' else (4,3,2)):
                for g in combinations(sorted(row),size):
                    candidates[g].append(j)
        while True:
            best = None
            for g,users in candidates.items():
                if len(users)<2:
                    continue
                feasible = [j for j in users if terms[j].issuperset(g) and
                            len(terms[j])-len(g)<=4*(3-len(groups[j]))]
                if len(feasible)>=2:
                    rank = ((len(feasible)-1)*price(g),len(g),g,feasible)
                    if best is None or rank>best:
                        best = rank
            if best is None:
                break
            _,_,g,users = best
            for j in users:
                groups[j].append(g)
                terms[j].difference_update(g)
    for j,w in enumerate(rows):
        if mode in ('direct','lut'):
            ix = order(w,mode)
            groups[j] = [tuple(sorted((i,w[i]) for i in ix[k:k+4] if w[i])) for k in range(0,16,4)]
        else:
            assert mode in ('compact','share','quad')
            tail = sorted(terms[j])
            groups[j] += [tuple(tail[k:k+4]) for k in range(0,len(tail),4)]
            groups[j] += [()]*(4-len(groups[j]))
        assert len(groups[j])==4
        assert sorted(t for g in groups[j] for t in g)==[(i,v) for i,v in enumerate(w) if v]
    return groups


def main():
    rows = json.loads((ROOT.parent/'stage137/weights.json').read_text())
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rows mode active unique reused multi_saved max_users private_cost shared_cost'.split())
        for n in (4,8,16,32):
            for mode in ('direct','compact','lut','quad','share'):
                groups = plan(rows[:n],mode)
                c = Counter(g for row in groups for g in row if g)
                out.writerow([n,mode,sum(c.values()),len(c),sum(c.values())-len(c),
                              sum(v-1 for g,v in c.items() if len(g)>1),max(c.values()),
                              sum(v*price(g) for g,v in c.items()),sum(map(price,c))])


if __name__=='__main__':
    main()
