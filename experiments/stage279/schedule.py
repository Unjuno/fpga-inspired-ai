"""Fit rank checkpoints by dynamic programming on earlier positions only."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import csv
ROOT = Path(__file__).resolve().parent
WAYS = (1,2,4,8,16,32)
DELAYS = (0,5,16,64)


def attempts(hist,i):
    return hist[0]+sum(n for rank,n in hist.items() if rank>i)


def count(hist,w,plan):
    prev = checks = candidates = 0
    for j in plan:
        live = attempts(hist,prev)
        checks += live
        candidates += live*(j-prev)*(32//w)
        prev = j
    assert prev==w
    return checks,candidates


def fit(hist,w,delay):
    dp = [(0,0,())]
    for j in range(1,w+1):
        dp.append(min((cost+attempts(hist,i)*(8*(32//w)*(j-i)+delay),n+1,plan+(j,))
                      for i,(cost,n,plan) in enumerate(dp)))
    return dp[-1][-1]


def main():
    data = defaultdict(Counter)
    with (ROOT.parent/'stage278/raw.csv').open() as f:
        for r in csv.DictReader(f):
            data[r['dataset'],int(r['ways'])][int(r['first_rank'])] += int(r['positions'])
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('ways delay policy plan tokens skips candidates checks cost'.split())
        for w in WAYS:
            train = data['earlier',w]
            test = data['newer',w]
            assert sum(train.values())==319*94*3 and sum(test.values())==324*94*3
            for delay in DELAYS:
                learned = fit(train,w,delay)
                if w<=8:
                    def objective(plan):
                        checks,candidates = count(train,w,plan)
                        return (8*candidates+delay*checks,len(plan),plan)
                    brute = min(objective(p+(w,)) for n in range(w)
                                for p in combinations(range(1,w),n))
                    assert learned==brute[-1]
                for policy,plan in [('last',(w,)),('every',tuple(range(1,w+1))),('fit',learned)]:
                    checks,candidates = count(test,w,plan)
                    t = 324*95*3
                    skips = sum(test.values())-test[0]
                    cost = (t-skips)*2944+candidates*8+checks*delay
                    out.writerow([w,delay,policy,'-'.join(map(str,plan)),t,skips,candidates,checks,cost])
                    if policy=='fit' and delay in (5,16):
                        print(w,delay,plan,round(100*(1-cost/(2944*t)),3))


if __name__=='__main__':
    main()
