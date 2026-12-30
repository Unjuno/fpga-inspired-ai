"""Median paired rollout latency including the first prediction."""
import csv
from pathlib import Path
from statistics import median
for n in (341,342,344,345):
    with (Path(__file__).resolve().parent.parent/f'stage{n}/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    data = {(r['mode'],r['input'],r['window'],r['rep'],r['path']):r for r in rows}
    for mode in ('reference','greedy','full3'):
        for p in dict.fromkeys(r['path'] for r in rows):
            sample = [k for k in data if k[0]==mode and k[-1]==p]
            control = 'full' if n==341 else 'dense'
            print(n,mode,p,*(round(median(int(data[k][field]) for k in sample)/1e6,3)
                              for field in ('elapsed_ns','head_ns')),
                  round(median(int(data[k]['elapsed_ns'])/int(data[k[:-1]+(control,)]['elapsed_ns']) for k in sample),4),
                  sum(int(data[k].get('skips',0)) for k in sample if k[3]=='0'))
    if n==345:
        for mode in ('reference','greedy','full3'):
            sample = [k for k in data if k[0]==mode and k[-1]=='shared']
            print(mode,'shared/duplicate head',round(median(
                int(data[k]['head_ns'])/int(data[k[:-1]+('duplicate',)]['head_ns'])
                for k in sample),4))
