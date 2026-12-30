"""Hold the synthetic job delay in nanoseconds constant across clock rates."""
from pathlib import Path
import csv
import sys
from math import ceil
from statistics import median
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage426'))
sys.path.insert(0,str(ROOT.parent/'stage415'))
from compare426 import routes
from banks415 import workloads,model

if __name__=='__main__':
    traces=list(workloads())
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('stage slots ns_per_unit order route_seed mhz cycles us'.split())
        for stage in (418,425):
            for slots in (12,24):
                for r in routes(stage,slots):
                    mhz=float(r['mhz'])
                    for unit in (20,40,80):
                        for order in ('phase','mixed'):
                            samples=[]
                            for (_,name,_),jobs in traces:
                                if name!=order:
                                    continue
                                timed=[(*j[:4],ceil(j[4]*unit*mhz/1000)) for j in jobs]
                                assert min(x[4] for x in timed)>=3
                                samples.append(model(timed,slots//6,shared=stage==425)[1][0])
                            assert len(samples)==32
                            w.writerow([stage,slots,unit,order,r['seed'],mhz,median(samples),median(samples)/mhz])
