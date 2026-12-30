"""Finite FCFS replay using the actual Stage 355 group timings."""
from pathlib import Path
from bisect import bisect_right
import csv
import random
from statistics import median
ROOT = Path(__file__).resolve().parent
SIZES = (1,2,4,8)
POLICIES = ('one','two','four','eight','ready')


def replay(arrivals,cost,policy):
    finish = start = 0
    latency,wait = [],[]
    counts = dict.fromkeys(SIZES,0)
    while start<len(arrivals):
        now = max(finish,arrivals[start])
        if policy=='ready':
            ready = bisect_right(arrivals,now)-start
            legal = [n for n in SIZES if start%n==0 and n<=ready]
            n = max(legal)
        else:
            n = SIZES[POLICIES.index(policy)]
        launch = max(now,arrivals[start+n-1])
        finish = launch+cost[start,n]
        for a in arrivals[start:start+n]:
            wait.append(launch-a)
            latency.append(finish-a)
        counts[n]+=1
        start += n
    return [finish,median(latency),sorted(latency)[151],max(latency),sum(wait),*counts.values()]


def main():
    with (ROOT.parent/'stage355/raw.csv').open() as f:
        table = {(r['mode'],int(r['start'])-408,int(r['streams'])):int(r['elapsed_ns'])
                 for r in csv.DictReader(f) if int(r['tile'])>0}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','rate','seed','policy','finish_ns','median_ns','p95_ns','max_ns','wait_ns','b1','b2','b4','b8'])
        for mode in ('reference','greedy','full3'):
            cost = {(i,n):v for (m,i,n),v in table.items() if m==mode}
            for rate in (100,300,500,600):
                for seed in range(32):
                    rng = random.Random(35700+seed)
                    arrivals = [0]
                    for _ in range(159):
                        arrivals.append(arrivals[-1]+round(1e9*rng.expovariate(rate)))
                    for policy in POLICIES:
                        out.writerow([mode,rate,seed,policy,*replay(arrivals,cost,policy)])


if __name__=='__main__':
    main()
