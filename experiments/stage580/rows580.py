"""Measure complete count lookup including the five-weight selector."""
from pathlib import Path
from time import perf_counter_ns
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage579'))
from chain579 import Chain, Winner, split, fit, data, policy, T


def main():
    base,_ = split()
    counts = fit(base)
    old,shared = Winner(counts),Chain(counts)
    config = policy(564,'2')
    def fetch(path,x):
        if path==0:
            return old(x,config)
        shared.mode = path-1
        return shared(x,config)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain batch repeat n flat_ns exact_ns scaled_ns error changed'.split())
        for d in (329,364):
            rows = data(d)[:,:4]
            for batch in (32,256):
                for path in range(3):
                    fetch(path,rows[:batch])
                for r in range(3):
                    times = np.zeros(3,dtype=np.int64)
                    error = changed = 0
                    for i,x in enumerate(rows.split(batch)):
                        results = {}
                        for j in range(3):
                            k = (i+j+r)%3
                            start = perf_counter_ns()
                            results[k] = fetch(k,x)
                            times[k] += perf_counter_ns()-start
                        p,w = results[0]
                        for k in (1,2):
                            q,v = results[k]
                            error = max(error,float((p-q).abs().max()))
                            changed += int((w!=v).sum())
                    out.writerow([d,batch,r,len(rows),*times,error,changed])
                    f.flush()


if __name__=='__main__':
    main()
