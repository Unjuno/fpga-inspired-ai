"""Sweep a symmetric limit on cumulative accepted reads."""
from pathlib import Path
import csv
import sys
from statistics import median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage519'))
from skew519 import delays, run


def sweep():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('depth skew seed policy cycles peak gap0 gap1'.split())
        for d in (8,16):
            for skew in ('even','0','1'):
                for seed in range(51,83):
                    delay = delays(seed,skew)
                    for m in ('strict','bypass','1','2','3','4','6','8','12','16'):
                        cap = int(m) if m.isdigit() else None
                        trace,stats = run(d,'tail',seed,'bypass' if cap else m,delay,cap)
                        times = [[],[]]
                        peak = lead = 0
                        for t,r in enumerate(trace):
                            if r[1]:
                                lead += 1 if r[2]<2048 else -1
                                peak = max(peak,abs(lead))
                            if r[-1]>=0:
                                times[r[-1]//512].append(t)
                        assert lead==0 and (cap is None or peak<=cap)
                        gaps = [max(b-a for a,b in zip(v,v[1:])) for v in times]
                        out.writerow([d,skew,seed,m,stats[0],peak,*gaps])


if __name__=='__main__':
    sweep()
    with (ROOT/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for d,m in dict.fromkeys((r['depth'],r['policy']) for r in rows):
        group = [r for r in rows if (r['depth'],r['policy'])==(d,m)]
        print(d,m,*(median(int(r['cycles']) for r in group if r['skew']==s)
                    for s in ('even','0','1')))
