"""Direct paired comparison of native and Python feedback paths."""
from pathlib import Path
import csv
from statistics import median
with Path(__file__).with_name('raw.csv').open() as f:
    times = {(r['streams'],r['mode'],r['rep'],r['path']):int(r['elapsed_ns']) for r in csv.DictReader(f)}
for n in ('1','4'):
    for m in ('reference','greedy','full3'):
        def ratio(a,b):
            return round(median(times[n,m,str(i),a]/times[n,m,str(i),b] for i in range(6)),3)
        print(n,m,*(ratio(p,'cpp_'+p) for p in ('direct','pingpong','dual')),
              ratio('cpp_direct','cpp_pingpong'),ratio('cpp_direct','cpp_dual'))
