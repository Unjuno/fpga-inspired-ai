"""Hold request delays fixed and vary return priority and bandwidth."""
from pathlib import Path
import sys
import csv
from statistics import median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage497'))
from model497 import model, SEEDS, DEPTHS

POLICIES = ('ordered','due','oldest')
PERIODS = (1,2,4)


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('profile seed depth period policy cycles peak overtakes blocked refused'.split())
        for profile in ('jitter','tail'):
            for period in PERIODS:
                for d in DEPTHS:
                    by_policy = []
                    for policy in POLICIES:
                        times = []
                        for seed in SEEDS:
                            _,stats = model(d,profile,seed,policy=policy,period=period)
                            out.writerow([profile,seed,d,period,policy,*stats])
                            times.append(stats[0])
                        by_policy.append(median(times))
                    print(profile,period,d,*by_policy)


if __name__=='__main__':
    main()
