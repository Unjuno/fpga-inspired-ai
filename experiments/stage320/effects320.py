"""Paired factorial contrasts across starting placements."""
from pathlib import Path
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT.parent/'stage317/raw.csv').open() as f:
        records = list(csv.DictReader(f))
    draws = np.random.default_rng(320).integers(12,size=(20000,12))
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['budget','metric','effect','mean','lo','hi','wins','ties','losses'])
        for budget in (32,64,96):
            for metric in ('calibration','total'):
                values = {(r['method'],int(r['seed'])):int(r[metric]) for r in records if int(r['budget'])==budget}
                a,b,c,d,h = [np.array([values[m,i] for i in range(12)])
                             for m in ('walk','lock','rollback','both','hill')]
                effects = {'locking':(b-a+d-c)/2,'rollback':(c-a+d-b)/2,
                           'interaction':d-c-b+a,'both_vs_hill':d-h,'both_vs_walk':d-a}
                for name,x in effects.items():
                    interval = np.percentile(x[draws].mean(axis=1),[2.5,97.5])
                    out.writerow([budget,metric,name,x.mean(),*interval,(x>0).sum(),(x==0).sum(),(x<0).sum()])


if __name__=='__main__':
    main()
