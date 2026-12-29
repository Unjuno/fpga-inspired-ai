"""Alternate exact single-row optimization with fixed choices on other rows."""
import csv
import json
import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage142'))
from groups import plan,price


@lru_cache(None)
def candidates(w):
    return {sum(1<<i for i in g):tuple((i,w[i]) for i in g if w[i])
            for g in combinations(range(16),4)}


def marginal(w,used):
    groups = candidates(tuple(w))
    costs = {m:0 if g in used else price(g) for m,g in groups.items()}

    @lru_cache(None)
    def solve(mask):
        if not mask:
            return 0,()
        first = mask & -mask
        rest = [1<<i for i in range(16) if mask & (1<<i) and (1<<i)!=first]
        result = (100,())
        for a,b,c in combinations(rest,3):
            part = first|a|b|c
            score,tail = solve(mask^part)
            result = min(result,(costs[part]+score,(part,)+tail))
        return result

    score,parts = solve(65535)
    solve.cache_clear()
    return score,[groups[m] for m in parts]


def metrics(groups):
    active = [g for row in groups for g in row if g]
    return sum(map(price,set(active))),len(active)-len(set(active))


def optimize(rows,initial):
    groups = plan(rows,initial)
    yield 0,groups,0
    for sweep in range(1,101):
        edits = 0
        for j,w in enumerate(rows):
            used = {g for k,row in enumerate(groups) if k!=j for g in row if g}
            old = sum(price(g) for g in groups[j] if g not in used)
            if not used.intersection(candidates(tuple(w)).values()) and initial=='lut' and sweep==1:
                continue
            score,choice = marginal(w,used)
            if score<old:
                assert sorted(t for g in choice for t in g)==[(i,v) for i,v in enumerate(w) if v]
                groups[j] = choice
                edits += 1
        yield sweep,groups,edits
        if not edits:
            return
    raise RuntimeError('did not converge')


def main():
    weights = json.loads((ROOT.parent/'stage137/weights.json').read_text())
    plans = {}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rows initial sweep edits cost reused'.split())
        for n in (4,8,16):
            for mode in ('lut','share'):
                for sweep,groups,edits in optimize(weights[:n],mode):
                    out.writerow([n,mode,sweep,edits,*metrics(groups)])
                    f.flush()
                plans[f'{n}_{mode}'] = groups
    (ROOT/'plans.json').write_text(json.dumps(plans,sort_keys=True)+'\n')


if __name__=='__main__':
    main()
