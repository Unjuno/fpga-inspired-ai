"""Wall time, throughput, paired speedup, overlap, worker CPU and first completion."""
from pathlib import Path
from statistics import median
import csv
import sys
for n in sys.argv[1:] or ['359']:
    with (Path(__file__).resolve().parent.parent/f'stage{n}/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for streams,groups,mode in dict.fromkeys((r['streams'],r['groups'],r['mode']) for r in rows):
        block = [r for r in rows if (r['streams'],r['groups'],r['mode'])==(streams,groups,mode)]
        base = 'direct' if n!='360' else 'ring1'
        control = {r['rep']:int(r['elapsed_ns']) for r in block if r['path']==base}
        for path in dict.fromkeys(r['path'] for r in block):
            batch = [r for r in block if r['path']==path]
            def med(field):
                return median(int(r[field]) for r in batch)
            elapsed = med('elapsed_ns')
            print(n,streams,groups,mode,path,round(elapsed/1e6,2),round(int(streams)*int(groups)*32e9/elapsed),
                  round(median(control[r['rep']]/int(r['elapsed_ns']) for r in batch),3),
                  *(round(med(k)/1e6,2) for k in ('overlap_ns','cpu_ns','first_ns')))
