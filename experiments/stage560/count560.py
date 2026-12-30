"""Measure context reuse with a training-only interpolated count baseline."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import csv
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage556'))
from lut556 import data, V


def fit(rows):
    counts = defaultdict(Counter)
    for row in rows.tolist():
        for i in range(5):
            counts[tuple(row[i:4])][row[4]] += 1
    return counts


def predict(counts,rows):
    uni = np.full(V,.5)
    for y,n in counts[()].items():
        uni[y] += n
    uni /= uni.sum()
    for row in rows.tolist():
        y = row[4]
        p = uni.copy()
        for i in range(3,-1,-1):
            cnt = counts.get(tuple(row[i:4]))
            if cnt:
                p *= len(cnt)
                for word,n in cnt.items():
                    p[word] += n
                p /= sum(cnt.values())+len(cnt)
        ctx = counts.get(tuple(row[:4]))
        label = 'unseen' if not ctx else 'repeat' if y in ctx else 'new_target'
        yield label,p,y


def score(counts,rows):
    groups = defaultdict(list)
    for label,p,y in predict(counts,rows):
        metrics = (-np.log(p[y]),int(p.argmax()==y),int(y not in counts[()]))
        for k in ('all',label):
            groups[k].append(metrics)
    return groups


if __name__=='__main__':
    counts = fit(data(352))
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain group n nll acc unseen_target'.split())
        for domain in (329,364):
            for label,g in score(counts,data(domain)).items():
                out.writerow([domain,label,len(g),*np.mean(g,axis=0)])
