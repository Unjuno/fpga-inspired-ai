"""Match initially equal-width channels into nested balanced exchange groups."""
from pathlib import Path
import csv
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage316'))
from passes316 import Walk,SEEDS,run_search
from search306 import thresholds

METHODS = ('hill','shuffle','adjacent','similar','distant')


def merge(nodes,dist):
    # Greedy matching by average cross-cluster distance. All sizes are equal.
    edges = sorted((sum(int(dist[i,j]) for i in a for j in b),a,b)
                   for k,a in enumerate(nodes) for b in nodes[k+1:])
    used = set()
    pairs = []
    for _,a,b in edges:
        if a not in used and b not in used:
            used.update((a,b))
            pairs.append(a+b)
    return pairs


class Multi(Walk):
    def __init__(self,method,seed,span=8):
        super().__init__('hill',seed)
        self.grouping = method
        self.span = span

    def propose(self,t):
        if not t or self.grouping=='hill' or t>2*self.span:
            return super().propose(t)
        groups = self.groups[4 if t<=self.span else 2]
        hi = [g for g in groups if g&self.mask==g]
        lo = [g for g in groups if g&self.mask==0]
        assert len(hi)==len(lo)==len(groups)//2
        indices = self.rng.choice(len(hi)*len(lo),4,replace=False)
        return [self.mask^hi[i//len(lo)]^lo[i%len(lo)] for i in indices]


def prepare(jobs,traces):
    x = np.concatenate([a for trace in traces for a,_ in trace])
    flip = ((x>=thresholds('floor2').numpy())!=(x>=thresholds('floor4').numpy()))
    dist = (flip[:,:,None]!=flip[:,None,:]).sum(0)
    with (ROOT/'groups.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['method','seed','width','group','mask'])
        for (method,seed),job in jobs.items():
            if method=='hill':
                continue
            rng = np.random.default_rng(32100+seed)
            job.groups = {2:[],4:[]}
            for state in (0,1):
                nodes = [(i,) for i in range(32) if job.mask>>i&1==state]
                if method=='shuffle':
                    rng.shuffle(nodes)
                for width in (2,4):
                    if method in ('similar','distant'):
                        nodes = merge(nodes,dist if method=='similar' else -dist)
                    else:
                        nodes = [a+b for a,b in zip(nodes[::2],nodes[1::2])]
                    job.groups[width].extend(sum(1<<i for i in node) for node in nodes)
            for width,groups in job.groups.items():
                out.writerows((method,seed,width,i,g) for i,g in enumerate(groups))


if __name__=='__main__':
    run_search(ROOT,{(m,s):Multi(m,s) for m in METHODS for s in SEEDS},prepare)
