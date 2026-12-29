"""Repeat stage 35 against every phase of a periodic schedule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stage35'))
import run as base
import numpy as np
import csv
import itertools


def shifted(d, cap):
    n = len(d)-1
    choices = set()
    for stride in range(1, n+1):
        for offset in range(1, stride+1):
            cuts = tuple(range(offset, n, stride))
            _, peak, extra = base.plan(d, cuts)
            for m in (128, 64, 32, 16):
                if peak*m*4 <= cap:
                    choices.add((-m, extra, peak, cuts))
    neg, extra, peak, cuts = min(choices)
    return -neg, cuts, peak, extra


def main():
    x, y = base.load_digits(return_X_y=True)
    with Path(__file__).with_name('raw.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('shape seed cap policy micro cuts bytes replay ms acc diff'.split())
        for name, d in base.SHAPES.items():
            for seed in range(5, 15):
                data = base.train_test_split((x/16).astype('f'), y, stratify=y,
                                             random_state=seed, test_size=.25)
                _, _, ref = base.train(d, seed, data, base.select(d, 10**6, 'full'))
                jobs = list(itertools.product((96,160,224), ('periodic','shifted','search')))
                np.random.default_rng(seed).shuffle(jobs)
                for cap, policy in jobs:
                    choice = (shifted(d, cap*1024) if policy == 'shifted'
                              else base.select(d, cap*1024, policy))
                    m, cuts, peak, extra = choice
                    ms, acc, weights = base.train(d, seed, data, choice)
                    diff = max(abs(w-r).max() for w,r in zip(weights,ref))
                    writer.writerow([name,seed,cap,policy,m,str(cuts),m*peak*4,
                                     extra,ms,acc,diff])


if __name__ == '__main__':
    main()
