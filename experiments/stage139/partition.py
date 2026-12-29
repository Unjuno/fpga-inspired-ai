"""Partition each fixed dot into four independent four-input tables."""
import csv
import json
import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage137'))
from fanout import build,run

# Count distinct nonconstant output functions other than direct wires.
WIRES = {tuple((x>>i)&1 for x in range(16)) for i in range(4)}


@lru_cache(None)
def cost(values):
    sums = [sum(v for j,v in enumerate(values) if (x>>j)&1) for x in range(16)]
    functions = {tuple((y>>b)&1 for y in sums) for b in range(6)}
    return len(functions-WIRES-{(0,)*16})


@lru_cache(None)
def best(w):
    costs = {sum(1<<i for i in g):cost(tuple(w[i] for i in g))
             for g in combinations(range(16),4)}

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
    return [i for part in parts for i in range(16) if part&(1<<i)]


def order(w,mode):
    if mode=='direct':
        return list(range(16))
    if mode=='compact':
        return sorted(range(16),key=lambda i:w[i]==0)
    if mode=='lut':
        return best(tuple(w))
    raise ValueError(mode)


def permuted(rows,lanes,mode):
    indices = [order(w,mode) for w in rows]
    assert all(sorted(ix)==list(range(16)) for ix in indices)
    text = build([[w[i] for i in ix] for w,ix in zip(rows,indices)],lanes,4)
    for j,ix in enumerate(indices):
        wires = '{'+','.join(f'plane[{i}]' for i in reversed(ix))+'}'
        src = f'unit{j}(clk,first,plane,'
        assert text.count(src)==1
        text = text.replace(src,f'unit{j}(clk,first,{wires},')
    return text


if __name__=='__main__':
    rows = json.loads((ROOT.parent/'stage137/weights.json').read_text())
    with (ROOT/'cost.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['row','mode','functions','indices'])
        for j,w in enumerate(rows[:8]):
            for mode in ('direct','compact','lut'):
                ix = order(w,mode)
                score = sum(cost(tuple(w[k] for k in ix[i:i+4])) for i in range(0,16,4))
                out.writerow([j,mode,score,json.dumps(ix)])
    run(ROOT,[(n,1,m) for n in (4,8) for m in ('compact','lut')],permuted)
