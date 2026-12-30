"""Resample whole source stages jointly across heads and decoding modes."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
POLICIES = ('lane','start','blind','floor3','floor4','random')
MODES = ('reference','greedy','full3')


def main():
    totals = np.zeros((13,3,6,3),dtype=np.int64)
    with (ROOT.parent/'stage307/raw.csv').open() as f:
        for r in csv.DictReader(f):
            if r['policy'] not in POLICIES:
                continue
            stage = int(r['input'].split('_')[0])-293
            assert 0<=stage<13
            totals[stage,MODES.index(r['mode']),POLICIES.index(r['policy'])] += (
                32,int(r['skips']),int(r['cost']))
    assert np.all(totals[...,0]==totals[:,0,0,0,None,None])
    rng = np.random.default_rng(310)
    samples = totals[rng.integers(13,size=(20000,13))].sum(axis=1)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','control','metric','delta','lo','hi','positive_stages'])
        for i,mode in enumerate(MODES):
            for j,p in enumerate(POLICIES[1:],1):
                for k,metric,scale in ((1,'skip_pp',100),(2,'words_saved',-1)):
                    def diff(a):
                        return scale*(a[...,i,0,k]-a[...,i,j,k])/a[...,i,0,0]
                    out.writerow([mode,p,metric,diff(totals.sum(axis=0)),
                                  *np.percentile(diff(samples),[2.5,97.5]),int((diff(totals)>0).sum())])


if __name__=='__main__':
    main()
