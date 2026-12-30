"""Pair greedy rollouts with bypass, isolating the original first-window sample."""
from pathlib import Path
from collections import defaultdict,Counter
import csv
ROOT = Path(__file__).resolve().parent


def main():
    groups = defaultdict(Counter)
    base = {}
    for stage in (224,226):
        with (ROOT.parent/f'stage{stage}/raw.csv').open() as f:
            for r in csv.DictReader(f):
                key = r['seed'],r['input'],int(r['window'])
                if r['mode']=='base':
                    base[key] = r
                ref = base[key]
                pos = 'first' if key[2]==0 else 'later'
                genre = 'code' if key[1].endswith('.py') else 'readme'
                g = groups[r['mode'],pos,genre]
                delta = int(r['correct'])-int(ref['correct'])
                g.update(windows=1,better=int(delta>0),worse=int(delta<0),
                         correct=int(r['correct']),baseline=int(ref['correct']),
                         delta=delta,prefix_delta=int(r['prefix'])-int(ref['prefix']),
                         repeat_delta=int(r['repeat4'])-int(ref['repeat4']))
    assert len(base)==957
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        fields = 'windows better worse correct baseline delta prefix_delta repeat_delta'.split()
        out.writerow(['mode','position','genre',*fields])
        for key,g in groups.items():
            out.writerow([*key,*[g[k] for k in fields]])
    for mode in sorted({k[0] for k in groups}):
        print(mode,*[groups[mode,p,g]['delta'] for p in ('first','later') for g in ('readme','code')])


if __name__=='__main__':
    main()
