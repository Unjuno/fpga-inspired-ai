"""Price extra anchor passes and serialized signature traffic in separate schedules."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage283'))
from summary import pool


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage mode policy windows scans queries extra_bounds scoring overhead serial baseline'.split())
        for stage in (283,284):
            for (mode,policy),r in pool(stage).items():
                n = r['windows']
                scans = 32*n-r['skips']
                queries = 31*n
                extra = r['bounds']-queries
                assert extra>=0
                overhead = 386*extra
                if policy in ('byte4','sign4'):
                    overhead += 97*(queries+scans)
                if policy in ('token4','suffix4'):
                    continue  # No measured tag lookup schedule for these two.
                baseline = 32*n*2944
                serial = r['cost']+overhead
                out.writerow([stage,mode,policy,n,scans,queries,extra,r['cost'],overhead,serial,baseline])
                print(mode,policy,round(100*(1-r['cost']/baseline),2),round(100*(1-serial/baseline),2))


if __name__=='__main__':
    main()
