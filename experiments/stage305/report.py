"""Pool skips per allocation, including the original seed 301."""
from pathlib import Path
import csv
from statistics import median

ROOT = Path(__file__).resolve().parent
for mode in ('reference','greedy','full3'):
    scores = {}
    for stage in (301,305):
        with (ROOT.parent/f'stage{stage}/raw.csv').open() as f:
            for r in csv.DictReader(f):
                if r['mode']==mode:
                    p = r['policy']
                    scores[p] = scores.get(p,0)+int(r['skips'])
    draws = [v for p,v in scores.items() if 'random' in p and p!='nearrandom']
    assert len(draws)==13
    print(mode,*(round(100*x/36768,3) for x in (min(draws),median(draws),max(draws))),
          *(sum(v>scores[p] for v in draws) for p in ('floorchannel','floor3','floorrandom')))
