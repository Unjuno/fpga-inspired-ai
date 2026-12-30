"""Retrospective head-level selection from the first three placement pairs."""
import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(stage):
    with (ROOT.parent/f'stage{stage}/raw.csv').open() as f:
        return {(int(r['head']),int(r['placement']),r['mode']):r for r in csv.DictReader(f)}


def delta(rows,h,p,key):
    return float(rows[h,p,'spatial'][key])-float(rows[h,p,'base'][key])


def main():
    pilot,test = read(464),read(466)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head placement policy mode delta_mhz delta_cells delta_wires'.split())
        for h in (116,117,118):
            gains = [delta(pilot,h,p,'mhz') for p in (1,2,3)]
            policies = {'always':True,'median':median(gains)>0,'strict':min(gains)>0}
            for policy,apply in policies.items():
                for p in (4,5,6):
                    diff = [delta(test,h,p,k) if apply else 0 for k in ('mhz','cells','wires')]
                    out.writerow([h,p,policy,'spatial' if apply else 'base',*diff])
    with (ROOT/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for policy in policies:
        group = [r for r in rows if r['policy']==policy]
        print(policy,[r['head'] for r in group if r['mode']=='spatial' and r['placement']=='4'],
              *(sum(float(r[k]) for r in group)/len(group)
                for k in ('delta_mhz','delta_cells','delta_wires')))


if __name__=='__main__':
    main()
