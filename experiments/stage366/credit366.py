"""Reconstruct a lossless input FIFO in front of the recorded dispatcher."""
from bisect import bisect_right
import csv
from pathlib import Path
from collections import defaultdict
ROOT = Path(__file__).resolve().parent


def main():
    jobs = defaultdict(list)
    with (ROOT.parent/'stage365/raw.csv').open() as f:
        for r in csv.DictReader(f):
            jobs[r['load'],r['rep'],r['policy']].append(r)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['load','rep','policy','capacity','delayed','peak','external_ns','p95_external',
                      'p95_internal','p95_total','peak_excess'])
        for key,rows in jobs.items():
            arrival,launch,finish = ([int(r[k]) for r in rows] for k in ('arrival','launch','finish'))
            for capacity in (8,16,32,64):
                # Each request releases its descriptor on dispatch. Keep source
                # timestamps when the FIFO is full and refill at zero delay.
                admitted = [max(t,launch[i-capacity] if i>=capacity else 0) for i,t in enumerate(arrival)]
                assert all(a<=b for a,b in zip(admitted,launch))
                peak = max(i+1-bisect_right(launch,t) for i,t in enumerate(admitted))
                assert peak<=capacity
                ext = [t-a for t,a in zip(admitted,arrival)]
                internal = [t-a for t,a in zip(finish,admitted)]
                total = [t-a for t,a in zip(finish,arrival)]
                assert all(a+b==c for a,b,c in zip(ext,internal,total))
                # Descriptor demand at original arrivals before any throttling.
                excess = max(0,max(i+1-bisect_right(launch,t) for i,t in enumerate(arrival))-capacity)
                out.writerow([*key,capacity,sum(x>0 for x in ext),peak,sum(ext),
                              *(sorted(v)[63] for v in (ext,internal,total)),excess])


if __name__=='__main__':
    main()
