"""Re-rank all previously scored balanced masks using the same pressure model."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage327'))
from pressure327 import pressure,thresholds


def main():
    lo,hi = (thresholds(p).tolist() for p in ('floor2','floor4'))
    bank = {}
    for stage in (306,311,316,321,325):
        with (ROOT.parent/f'stage{stage}/raw.csv').open() as f:
            for i,r in enumerate(csv.DictReader(f)):
                mask = int(r['mask'])
                total = int(r['total'])
                if mask in bank:
                    assert bank[mask][0]==total
                    continue
                cuts = [b if mask>>j&1 else a for j,(a,b) in enumerate(zip(lo,hi))]
                bank[mask] = (total,sum(pressure(cuts)),stage,i)
    best = -1
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mask','total','pressure','stage','index','front'])
        for mask,(score,p,stage,i) in sorted(bank.items(),key=lambda x:(x[1][1],-x[1][0])):
            out.writerow([mask,score,p,stage,i,int(score>best)])
            best = max(best,score)


if __name__=='__main__':
    main()
