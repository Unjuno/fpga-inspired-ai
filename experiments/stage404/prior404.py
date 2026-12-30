"""Transfer six cost triplets from the first affinity path to the second."""
from pathlib import Path
from statistics import median_low
import sys
import csv
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage402'))
from replay402 import load,ARMS


def context(group):
    r=group['bulk']
    return r['cores'],r['cap']


def evaluate(groups):
    train=[g for (path,_,_),g in groups.items() if path==0]
    test=[g for (path,_,_),g in sorted(groups.items()) if path==1]
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('phase step cores cap policy arm probe ns cpu_ns'.split())
        for policy in ('capacity','frozen','greedy','refresh','cold'):
            state={k:[median_low(int(g[a]['feedback_us']) for g in train if context(g)==k)
                      for a in ARMS] for k in set(map(context,train))}
            visits=dict.fromkeys(state,0)
            for g in test:
                k=context(g)
                means=state[k]
                j=visits[k]
                probe=0
                idx=min(range(3),key=means.__getitem__)
                if policy=='capacity':
                    idx=ARMS.index(g['capacity']['arm'])
                elif policy=='cold' and j<3:
                    idx=j
                    probe=1
                elif policy=='refresh' and j%4==3:
                    idx=(j//4)%3
                    probe=1
                r=g[ARMS[idx]]
                if policy in ('greedy','refresh','cold'):
                    us=int(r['feedback_us'])
                    means[idx]=us if policy=='cold' and j<3 else (means[idx]+us)//2
                visits[k]+=1
                w.writerow([r['phase'],r['step'],*k,policy,r['arm'],probe,r['ns'],r['cpu_ns']])


if __name__=='__main__':
    evaluate(load())
    with (ROOT/'raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    for p in ('capacity','frozen','greedy','refresh','cold'):
        g=[r for r in rows if r['policy']==p]
        print(p,*(sum(int(r[k]) for r in g) for k in ('ns','cpu_ns','probe')))
