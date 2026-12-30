"""Resample entire source stages, keeping paired seeds and windows together."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(stage,mode):
    with (ROOT.parent/f'stage{stage}/raw.csv').open() as stream:
        return {(r['input'],r['seed'],r['window']):r for r in csv.DictReader(stream)
                if r['mode']==mode}


def main():
    rng = np.random.default_rng(243)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage delay source metric delta denominator rate low high positive negative'.split())
        for stage,base in [(241,read(224,'base')),(242,read(242,'-1'))]:
            assert base
            for kind in ('all','README.md','*.py'):
                keys = [k for k in base if kind=='all' or k[0].endswith(kind)]
                clusters = sorted({k[0].split('_')[0] for k in keys})
                assert len(clusters)==12
                index = [clusters.index(k[0].split('_')[0]) for k in keys]
                samples = rng.integers(12,size=(10000,12))
                sizes = np.bincount(index)
                for mode in ('0','4','16','32'):
                    alt = read(stage,mode)
                    assert alt.keys()==base.keys()
                    for metric in ('correct','prefix','repeat4'):
                        d = [int(alt[k][metric])-int(base[k][metric]) for k in keys]
                        totals = np.bincount(index,weights=d)
                        unit = 32 if metric=='correct' else 1
                        rates = totals[samples].sum(1)/(unit*sizes[samples].sum(1))
                        lo,hi = np.quantile(rates,[.025,.975])
                        out.writerow([stage,mode,kind,metric,sum(d),unit*len(keys),
                                      sum(d)/(unit*len(keys)),lo,hi,
                                      sum(totals>0),sum(totals<0)])


if __name__=='__main__':
    main()
